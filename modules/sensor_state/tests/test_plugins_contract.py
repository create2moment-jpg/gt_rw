"""Plug-ins (DR-16) and the CLI contract (DR-17): explicit enabling, API range, isolation, schemas for every result."""

from __future__ import annotations

import json
import sys

import pytest
from contract_check import validate_result
from helpers import moving_scene, reader_of

import sensor_state
from sensor_state import cli, facts, plugins, readers
from sensor_state.contract import check, schema


@pytest.fixture
def plugin_dir(tmp_path, monkeypatch):
    """A folder on sys.path where tests write small plug-in modules; everything they register is removed afterwards."""
    monkeypatch.syspath_prepend(str(tmp_path))
    before = (list(plugins._LOADED), dict(plugins._FAILED))
    yield tmp_path
    for name in list(sys.modules):
        if name.startswith("plug_"):
            del sys.modules[name]
    for n in [n for n in list(facts.discover()) if n.startswith("object_plug")]:
        facts.unregister(n)
    for n in [n for n in list(readers.discover()) if n.startswith("plug_")]:
        readers.unregister(n)
    plugins._LOADED[:] = before[0]
    plugins._FAILED.clear()
    plugins._FAILED.update(before[1])


GOOD = '''
from sensor_state.core.spec import Column, FactSpec

PLUGIN_API = (1, 1)

def compute(ctx):
    return {"object_key": ctx.keys, "n": [1] * len(ctx.keys)}

SPEC = FactSpec(name="object_plug_one", version=1, level="object", description="x", needs=("object",), compute=compute,
                columns=(Column("object_key", "text", "", "key", "never", "derived"), Column("n", "int", "", "n", "never", "t")))
PROFILES = {"plug_profile": '[profile]\\ndescription = "from a plug-in"\\n[build]\\nfacts = ["object_plug_one"]\\n'}
'''


def test_installed_is_not_enabled(plugin_dir):
    (plugin_dir / "plug_good.py").write_text(GOOD, encoding="utf-8")
    assert "object_plug_one" not in sensor_state.capabilities().result["fact_groups"]
    cap = sensor_state.capabilities(plugins=["plug_good"]).result
    assert cap["fact_groups"]["object_plug_one"] == 1 and cap["plugins"]["loaded"] == ["plug_good"]


def test_enable_list_in_config_file_and_set(plugin_dir, tmp_path):
    (plugin_dir / "plug_good.py").write_text(GOOD, encoding="utf-8")
    f = tmp_path / "mine.toml"
    f.write_text('[plugins]\nenabled = ["plug_good"]\n', encoding="utf-8")
    assert "object_plug_one" in sensor_state.capabilities(config_file=str(f)).result["fact_groups"]
    assert "plug_good" in sensor_state.capabilities(overrides=['plugins.enabled=["plug_good"]']).result["plugins"]["enabled"]


def test_a_plugin_profile_makes_facts_buildable_and_facts_must_be_explicit(plugin_dir, tmp_path):
    (plugin_dir / "plug_good.py").write_text(GOOD, encoding="utf-8")
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()), plugins=["plug_good"],
                             profile="plug_profile")
    assert res.exit_code == 0 and "object_plug_one" in res.result["rows"]
    res = sensor_state.build(out=str(tmp_path / "t"), reader=reader_of(moving_scene()), plugins=["plug_good"])
    assert "object_plug_one" not in res.result["rows"]  # installed and loaded, but not listed in build.facts
    res = sensor_state.build(out=str(tmp_path / "u"), reader=reader_of(moving_scene()), overrides=['build.facts=[]'])
    assert res.exit_code == 2 and "build.facts is empty" in res.problems[0].text


@pytest.mark.parametrize(("api", "ok"), [("(1, 1)", True), ("(0, 1)", True), ("(2, 3)", False), ("None", False), ('"x"', False)])
def test_plugin_api_range(plugin_dir, api, ok):
    (plugin_dir / "plug_api.py").write_text(GOOD.replace("PLUGIN_API = (1, 1)", f"PLUGIN_API = {api}").replace(
        "object_plug_one", "object_plug_api").replace("plug_profile", "plug_profile_api"), encoding="utf-8")
    cap = sensor_state.capabilities(plugins=["plug_api"]).result
    assert ("plug_api" in cap["plugins"]["loaded"]) is ok
    if not ok:
        assert (cap["plugins"]["failed"][0]["name"] == "plug_api" and "plug-in API" in cap["plugins"]["failed"][0]["reason"]) or \
            "PLUGIN_API" in cap["plugins"]["failed"][0]["reason"]


def test_a_failing_plugin_is_isolated_and_doctor_reports_it(plugin_dir):
    (plugin_dir / "plug_good.py").write_text(GOOD, encoding="utf-8")
    (plugin_dir / "plug_broken.py").write_text("raise RuntimeError('boom at D:\\\\secret\\\\place\\\\x.py')\n", encoding="utf-8")
    res = sensor_state.doctor(plugins=["plug_broken", "plug_good", "plug_missing"])
    failed = {c["check"]: c for c in res.result["checks"] if not c["ok"]}
    assert res.exit_code == 1 and {"plugin plug_broken", "plugin plug_missing"} <= set(failed)
    assert "secret" not in json.dumps(res.result) and "boom" in failed["plugin plug_broken"]["detail"]
    assert any(c["check"] == "plugin plug_good" and c["ok"] for c in res.result["checks"])  # the good one still works
    assert "object_plug_one" in sensor_state.capabilities(plugins=["plug_good"]).result["fact_groups"]
    assert "plug_broken" not in sensor_state.capabilities(plugins=["plug_broken"]).result["plugins"]["loaded"]


def test_a_bad_plugin_name_is_refused_not_imported(plugin_dir):
    plugins.load(["os.path; import x2", "../x"])
    assert all("not a module or entry-point name" in why for why in plugins.failures().values())


def test_the_plugin_option_works_on_every_command(plugin_dir, tmp_path, capsys):
    (plugin_dir / "plug_good.py").write_text(GOOD, encoding="utf-8")
    out = str(tmp_path / "s")
    sensor_state.build(out=out, reader="synthetic", data="basic")
    for argv in (["list"], ["schema"], ["config"], ["doctor"], ["capabilities"], ["validate", "--store", out],
                 ["views", "--store", out], ["gc", "--store", out, "--dry-run"],
                 ["build", "--reader", "synthetic", "--data", "basic", "--out", out, "--dry-run"]):
        assert cli.main([*argv, "--plugin", "plug_good", "--json"]) in (0, 1), argv
        capsys.readouterr()
    cli.main(["schema", "--plugin", "plug_good", "--json"])
    assert "object_plug_one" in json.loads(capsys.readouterr().out)["result"]["tables"]


# -- contract ------------------------------------------------------------------------------------------------------
def test_validator_basics():
    s = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer", "minimum": 1},
                                                              "b": {"enum": ["x", "y"]},
                                                              "c": {"type": "array", "items": {"type": "string"}}},
         "additionalProperties": False}
    assert check({"a": 1, "b": "x", "c": ["z"]}, s) == []
    assert any("missing 'a'" in e for e in check({}, s))
    assert any("expected integer" in e for e in check({"a": True}, s))
    assert any("below 1" in e for e in check({"a": 0}, s))
    assert any("not one of" in e for e in check({"a": 1, "b": "q"}, s))
    assert any("c[1]" in e for e in check({"a": 1, "c": ["z", 2]}, s))
    assert any("unexpected 'd'" in e for e in check({"a": 1, "d": 1}, s))


def test_every_command_result_fits_its_schema(tmp_path, capsys):
    out = str(tmp_path / "s")
    runs = [["build", "--reader", "synthetic", "--data", "basic", "--out", out],
            ["build", "--reader", "synthetic", "--data", "basic", "--out", out],  # nothing_to_do
            ["build", "--reader", "synthetic", "--data", "basic", "--out", out + "2", "--dry-run"],
            ["list"], ["list", "--store", out], ["schema"], ["validate", "--store", out], ["config"], ["doctor"],
            ["capabilities"], ["views", "--store", out], ["views", "--store", out, "--dialect", "spark"],
            ["gc", "--store", out, "--dry-run"], ["gc", "--store", out]]
    for argv in runs:
        code = cli.main([*argv, "--json", "--result-file", str(tmp_path / "r.json")])
        text = capsys.readouterr().out
        env = json.loads(text)
        assert code == 0, argv
        assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8")) == env  # --result-file is the same object
        assert validate_result(env) == [], (argv, validate_result(env))


def test_failure_envelopes_fit_the_envelope_schema(tmp_path, capsys):
    for argv in (["validate", "--store", str(tmp_path / "missing")], ["schema", "--table", "nope"],
                 ["build", "--reader", "nope", "--data", "x", "--out", str(tmp_path / "z")]):
        assert cli.main([*argv, "--json"]) == 2
        env = json.loads(capsys.readouterr().out)
        assert check(env, schema("envelope")) == [] and env["ok"] is False and env["problems"]


def test_result_file_is_written_even_when_the_command_fails(tmp_path, capsys):
    f = tmp_path / "r.json"
    assert cli.main(["validate", "--store", str(tmp_path / "missing"), "--result-file", str(f)]) == 2
    capsys.readouterr()
    assert json.loads(f.read_text(encoding="utf-8"))["exit_code"] == 2


def test_capabilities_names_the_commands_and_versions(capsys):
    cli.main(["capabilities", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert env["command"] == "capabilities" and {"build", "views", "gc", "capabilities"} <= set(env["result"]["commands"])
    subparsers = cli.parser()._subparsers
    assert subparsers is not None
    parser_commands = set(subparsers._group_actions[0].choices or ())
    assert parser_commands == set(env["result"]["commands"])  # the list cannot drift from the real commands


def test_every_schema_file_is_valid_json_with_a_declared_command():
    from sensor_state.app import COMMANDS

    for name in ("envelope", *COMMANDS):
        s = schema(name if name != "show_config" else "config")
        assert s["type"] == "object" and s["$schema"].startswith("https://json-schema.org/")



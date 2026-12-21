"""The profiling mode setting (perf.mode) and its export to started commands; the perf package is a stdlib leaf."""
from __future__ import annotations

import ast
import os
import sys
import tempfile

import helpers

WS = helpers.WS
PKG = os.path.join(WS, "backend", "gtdebug_backend", "perf")


def test_the_setting_is_declared_off_by_default_and_valid():
    from gtdebug_backend.perf.settings import SETTINGS
    from gtdebug_backend.settings.registry import SettingsRegistry
    with tempfile.TemporaryDirectory() as d:
        reg = SettingsRegistry(WS, env={}, user_file=os.path.join(d, "user.json"))
        schema = reg.schema()
        assert {s["key"] for s in SETTINGS} == {"perf.mode"} <= set(schema)
        assert not [e for e in reg.errors if "perf" in str(e)]
        s = schema["perf.mode"]
        assert s.default == "off" and s.choices == ["off", "L0", "L1", "L2"] and s.group == "advanced"
        assert reg.resolve(None)["perf.mode"]["value"] == "off"


def test_the_environment_variable_of_the_setting_resolves():
    from gtdebug_backend.settings.registry import SettingsRegistry
    with tempfile.TemporaryDirectory() as d:
        reg = SettingsRegistry(WS, env={"GTWB_PERF_MODE": "L0"}, user_file=os.path.join(d, "user.json"))
        row = reg.resolve(None)["perf.mode"]
        assert row["value"] == "L0" and row["source"] == "env"


def test_launch_env_exports_only_a_non_off_mode_and_never_overrides_the_environment():
    from gtdebug_backend import perf
    assert perf.launch_env("off", {}) == {}
    assert perf.launch_env("bogus", {}) == {} and perf.launch_env(None, {}) == {}
    assert perf.launch_env("L0", {}) == {"GTDEBUG_PROFILE": "L0", "GTDEBUG_PROFILE_ORIGIN": "setting"}
    assert perf.launch_env("L2", {"PATH": "x"})["GTDEBUG_PROFILE"] == "L2"
    assert perf.launch_env("L0", {"GTDEBUG_PROFILE": "off"}) == {}      # the environment beats the setting


def test_the_launcher_exports_the_setting_value(monkeypatch):
    from gtdebug_backend import launcher
    from gtdebug_backend.settings import registry as R

    class FakeReg:
        def resolve(self, run):
            return {"perf.mode": {"value": "L0", "source": "user"}}

    monkeypatch.setattr(R, "registry", lambda: FakeReg())
    assert launcher.perf_launch_env({}) == {"GTDEBUG_PROFILE": "L0", "GTDEBUG_PROFILE_ORIGIN": "setting"}
    assert launcher.perf_launch_env({"GTDEBUG_PROFILE": "L1"}) == {}

    def boom():
        raise RuntimeError("settings unavailable")

    monkeypatch.setattr(R, "registry", boom)
    assert launcher.perf_launch_env({}) == {}      # a failing settings layer never fails a start


@helpers.needs_capture
def test_the_capture_and_the_setting_agree_on_the_variable_names_and_modes():
    sys.path.insert(0, os.path.join(WS, "adapters", "capture"))
    try:
        from gtdebug_backend import perf
        from gtdebug_capture import perf_gate
    finally:
        sys.path.remove(os.path.join(WS, "adapters", "capture"))
    assert (perf.ENV_MODE, perf.ENV_ORIGIN, tuple(perf.MODES)) == (perf_gate.ENV_MODE, perf_gate.ENV_ORIGIN, perf_gate.MODES)
    env = perf.launch_env("L0", {})
    assert perf_gate.resolve_mode(None, env) == ("L0", "setting")


def test_the_backend_perf_package_is_a_stdlib_leaf():
    std = set(sys.stdlib_module_names)
    for f in sorted(os.listdir(PKG)):
        if not f.endswith(".py"):
            continue
        with open(os.path.join(PKG, f), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                assert all(a.name.split(".")[0] in std for a in n.names), f
            elif isinstance(n, ast.ImportFrom):
                assert n.level == 0 and (n.module or "").split(".")[0] in std, f"{f}: {n.module}"

"""Profiling switch (perf_gate): mode precedence, invalid values, and 'off loads nothing' (decision 0009)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from gtdebug_capture import bundle_writer as bw
from gtdebug_capture import perf_gate as G
from gtdebug_capture import run_capture as rc

WS = Path(__file__).resolve().parents[2]


def test_precedence_cli_then_env_then_off():
    assert G.resolve_mode(None, {}) == ("off", "default")
    assert G.resolve_mode("", {}) == ("off", "default")
    assert G.resolve_mode(None, {"GTDEBUG_PROFILE": "L0"}) == ("L0", "env")
    assert G.resolve_mode("off", {"GTDEBUG_PROFILE": "L0"}) == ("off", "cli")   # the CLI beats the environment
    assert G.resolve_mode("L1", {"GTDEBUG_PROFILE": "L0"}) == ("L1", "cli")
    assert G.resolve_mode(None, {"GTDEBUG_PROFILE": "l2"}) == ("L2", "env")     # case-insensitive


def test_the_launcher_export_is_recorded_as_the_setting():
    env = {"GTDEBUG_PROFILE": "L0", "GTDEBUG_PROFILE_ORIGIN": "setting"}
    assert G.resolve_mode(None, env) == ("L0", "setting")
    assert G.resolve_mode("off", env) == ("off", "cli")


def test_an_invalid_mode_is_an_actionable_error():
    with pytest.raises(G.PerfModeError, match=r"use one of off, L0, L1, L2"):
        G.resolve_mode("fast", {})
    with pytest.raises(G.PerfModeError, match="GTDEBUG_PROFILE"):
        G.resolve_mode(None, {"GTDEBUG_PROFILE": "3"})
    with pytest.raises(SystemExit):
        rc.main(["--checkpoint", "x", "--profile", "turbo"])


def test_profile_option_is_parsed_and_defaults_to_none():
    assert rc.parse_args(["--checkpoint", "x"]).profile is None
    assert rc.parse_args(["--checkpoint", "x", "--profile", "L0"]).profile == "L0"


def test_off_gives_the_shared_null_profiler():
    p = G.make_profiler("off", "default", {})
    assert p is G.NULL and not p.enabled and p.io_observer() is None
    with p.phase("x"):
        pass
    it = iter([1, 2])
    assert p.instrument_iter(it) is it and p.finish() == []
    assert G.prof_of(object()) is G.NULL


def test_off_mode_imports_neither_perf_nor_perfkit_but_l0_does():
    code = (
        "import sys, os\n"
        "sys.path.insert(0, os.environ['AD'])\n"
        "from gtdebug_capture import run_capture as rc, perf_gate as G\n"
        "a = rc.parse_args(['--checkpoint', 'x'])\n"
        "mode, origin = G.resolve_mode(a.profile, {})\n"
        "p = G.make_profiler(mode, origin, {})\n"
        "p.lap('x'); p.mark('y'); p.finish()\n"
        "bad = sorted(m for m in sys.modules if m == 'perfkit' or m.startswith('perfkit.') or m.startswith('gtdebug_capture.perf.') or m == 'gtdebug_capture.perf')\n"
        "print('LOADED', bad)\n"
        "p = G.make_profiler('L0', 'cli', {})\n"
        "print('L0', 'gtdebug_capture.perf.profiler' in sys.modules)\n")
    env = {**os.environ, "AD": str(WS / "adapters" / "capture"), "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, cwd=str(WS), timeout=60)
    assert out.returncode == 0, out.stderr
    assert "LOADED []" in out.stdout and "L0 True" in out.stdout


def _bundle(root: Path, observer) -> dict[str, bytes]:
    w = bw.BundleWriter(root, run_id="r", io_observer=observer)
    w.begin_sequence("s1")
    for i in range(2):
        w.write_frame("s1", i, timestamp_ns=i, frame={}, tensors={"x": ("f32", [1.0, 2.0])})
    w.finalize()
    out = {}
    for f in sorted(root.rglob("*")):
        if f.is_file():
            data = f.read_bytes()
            if f.name == "manifest.json":
                m = json.loads(data)
                m.pop("created")
                data = json.dumps(m, sort_keys=True).encode()
            out[f.relative_to(root).as_posix()] = data
    return out


def test_an_io_observer_changes_no_byte_of_the_bundle(tmp_path):
    seen: list[tuple] = []
    plain = _bundle(tmp_path / "a", None)
    observed = _bundle(tmp_path / "b", lambda n, s, r: seen.append((n, s, r)))
    assert plain == observed and seen
    assert sum(1 for _ in seen) == 2 * 3 + 1   # per frame: tensor blob, index, frame json; plus the manifest

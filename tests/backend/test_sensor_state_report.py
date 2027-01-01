"""The button "Report" in the workbench: the request is checked, the arguments of the command are exact, only the page comes back, it is kept, and the write
guards hold. The module is a stand-in that prints its arguments as the page."""
from __future__ import annotations

import json
import types

import pytest
from gtdebug_backend.api.errors import BadRequest, StoreError
from gtdebug_backend.ext import sensor_state as ROUTES
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.sensor_state_view import metrics_report as REPORT
from gtdebug_backend.sensor_state_view.metrics_run import TooSlow
from gtdebug_backend.settings import registry as REG
from test_sensor_state_metrics import Env

FAKE = '''
import json, os, sys
with open(os.environ["FAKE_LOG"], "a") as f: f.write("start\\n")
print(json.dumps({"exit_code": 0, "problems": [], "result": {"html": "<!DOCTYPE html>" + json.dumps(sys.argv[1:]), "data": {"secret": 1}}}))
'''


@pytest.fixture()
def env(tmp_path, monkeypatch):
    e = Env(tmp_path, monkeypatch)
    (tmp_path / "report.py").write_text(FAKE, encoding="utf-8")
    monkeypatch.setattr(CLI, "REPORT", (str(tmp_path / "report.py"),))
    yield e
    REG.set_registry(e.prev)


def args_of(out: dict) -> list[str]:
    return json.loads(out["html"].removeprefix("<!DOCTYPE html>"))


def test_the_arguments_of_the_command_and_the_answer(env):
    out = env.post("report", run="m2")
    assert args_of(out) == [f"--store={env.store}", "--run=m2", "--baseline=none", "--no-file", "--timeout=510", "--json"]
    assert set(out) == {"html", "markdown", "name", "seconds", "cached"} and out["name"] == "report_model_r2.html"
    assert args_of(env.post("report", run="m2", baseline="m1", sensor_set="1v5r"))[2:] == ["--baseline=m1", "--no-file", "--timeout=510", "--json", "--sensor-set=1v5r"]


@pytest.mark.parametrize("doc", [{}, {"run": ""}, {"run": "nope"}, {"run": ["m1"]}, {"run": "m1", "baseline": "m1"}, {"run": "m1", "baseline": "nope"}, {"run": "m1", "baseline": "auto"},
                                 {"run": "m1", "out": "C:/x"}, {"run": "m1", "sensor_set": "../x"}, {"run": "m1", "client": "a b"}])
def test_a_request_that_makes_no_sense_starts_nothing(env, doc):
    with pytest.raises(BadRequest):
        env.post("report", **doc)
    assert env.starts() == 0


def test_the_same_page_is_made_once(env):
    assert not env.post("report", run="m1")["cached"] and env.post("report", run="m1")["cached"] and env.starts() == 1
    env.post("report", run="m1", baseline="m2")
    assert env.starts() == 2


def test_a_page_with_a_missing_part_is_a_page_and_anything_else_is_an_error(monkeypatch):
    def out(code, result, problems=()):
        return json.dumps({"exit_code": code, "result": result, "problems": list(problems)}).encode()

    said = [{"code": "X", "text": "the run is not there"}]
    assert REPORT.parse_report(0, out(0, {"html": "<p>"}), b"") == ("<p>", "") and REPORT.parse_report(1, out(1, {"html": "<p>", "markdown": "# m"}), b"") == ("<p>", "# m")
    with pytest.raises(BadRequest, match="not there"):
        REPORT.parse_report(2, out(2, {}, said), b"")
    for code, raw in ((0, out(0, {})), (1, out(1, {}, said)), (0, b"text"), (4, b"")):
        with pytest.raises(StoreError):
            REPORT.parse_report(code, raw, b"")
    monkeypatch.setattr(REPORT, "MAX_BYTES", 2)
    with pytest.raises(StoreError, match="larger"):
        REPORT.parse_report(0, out(0, {"html": "<p>"}), b"")


def test_a_page_that_takes_too_long_says_what_to_do(env, monkeypatch):
    m = ROUTES.metrics_of(env.app)
    seen = []

    def slow(_client, _argv, timeout, **_kw):
        seen.append(timeout)
        raise TooSlow("x")

    monkeypatch.setattr(m._runner, "run", slow)
    with pytest.raises(TooSlow, match=r"Time limit of the metrics.*export/report\.html"):
        env.post("report", run="m1")
    assert seen == [600.0]


def test_the_route_has_the_guards_of_the_other_calculations(monkeypatch):
    called = []
    monkeypatch.setattr(ROUTES, "require_json", lambda *_a: called.append("json"))
    monkeypatch.setattr(ROUTES, "launch_gate", lambda *_a: called.append("gate"))
    ROUTES.route_guard(types.SimpleNamespace(), "POST", ["metrics", "report"], {})
    assert called == ["json", "gate"]

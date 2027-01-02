"""The scenarios in the workbench: the request is checked, the arguments of the command are exact, the answer is kept, and a matching without the
wider rules is refused with its fix. The module is the stand-in of test_sensor_state_metrics (it echoes its arguments)."""
from __future__ import annotations

import json

import pytest
from gtdebug_backend.api.errors import BadRequest
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.sensor_state_view.metrics import DistanceMissing
from gtdebug_backend.settings import registry as REG
from test_sensor_state_metrics import RULE, Env


def widen(store, match_set: str, distances=(0.5, 1, 2, 4), any_class: bool = True) -> None:
    """Give a match set of the example store these rules."""
    path = store / "matches" / match_set / "manifest.json"
    rules = {f"d{int(d * 10)}": {**RULE, "distance_m": d} for d in distances} | ({"any": {**RULE, "distance_m": 2.0, "same_class": False}} if any_class else {})
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "rules": rules}), encoding="utf-8")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    e = Env(tmp_path, monkeypatch)
    monkeypatch.setattr(CLI, "SCENARIOS", (str(tmp_path / "fake.py"),))
    for m in ("m1", "m2"):
        widen(e.store, m)
    yield e
    REG.set_registry(e.prev)


def test_the_arguments_of_the_command(env):
    a = env.post("scenarios", runs=["m2", "m1"], where=["direction = 'oncoming'", "-1 < x_m AND class = 'PassengerCar'"], split="our_turn", edges=[2, 6.5, None], label_kind="auto", at="equal",
                 case={"run": 1, "band": 0})["answer"]["args"]
    assert a == [f"--store={env.store}", "--run=m2", "--run=m1", "--where=direction = 'oncoming'", "--where=-1 < x_m", "--where=class = 'PassengerCar'", "--split=our_turn", "--at=equal", "--json",
                 "--edges=2,6.5,inf", "--label-kind=auto", "--case-run=1", "--case-band=0"]
    a = env.post("scenarios", runs=["m1"])["answer"]["args"]
    assert a == [f"--store={env.store}", "--run=m1", "--split=none", "--at=own", "--json"]
    assert "--case-run=0" in (b := env.post("scenarios", runs=["m1"], case={"run": 0, "band": None})["answer"]["args"]) and not any(x.startswith("--case-band") for x in b)
    assert "--edges=-5,0,1.3889" in env.post("scenarios", runs=["m1"], split="closing_speed", edges=[-5, 0, 1.3889])["answer"]["args"]


@pytest.mark.parametrize("more", [
    {"runs": []}, {"runs": ["m1", "m1"]}, {"runs": ["nope"]}, {"runs": ["--store=x"]}, {"store": "C:/x"}, {"client": "a b"}, {"label_kind": "a' OR 'b"},
    {"where": "x_m > 1"}, {"where": [5]}, {"where": [""]}, {"where": ["x\0"]}, {"where": ["SELECT 1 FROM label_v"]}, {"where": ["x" * 9000]},
    {"split": "colour"}, {"split": None}, {"at": "best"}, {"edges": [0, 5]}, {"split": "distance", "edges": [5]}, {"split": "distance", "edges": [5, 5]}, {"split": "distance", "edges": [5, 1]},
    {"split": "distance", "edges": [None, 5]}, {"split": "distance", "edges": [0, None, 5]}, {"split": "distance", "edges": ["0", 5]}, {"split": "distance", "edges": [True, 5]},
    {"split": "distance", "edges": [0, 1e9]}, {"split": "distance", "edges": list(range(21))}, {"split": "distance", "edges": "0,5"},
    {"case": 1}, {"case": {"run": 1}}, {"case": {"run": -1}}, {"case": {"run": True}}, {"case": {"run": 0, "band": "1"}}, {"case": {"run": 0, "band": 99}}, {"case": {"run": 0, "x": 1}}])
def test_a_request_that_makes_no_sense_starts_nothing(env, more):
    with pytest.raises(BadRequest):
        env.post("scenarios", **{"runs": ["m1"], **more})
    assert env.starts() == 0


def test_a_number_that_is_none_is_refused(env):
    for bad in (float("nan"), float("inf")):
        with pytest.raises(BadRequest):
            env.post("scenarios", runs=["m1"], split="distance", edges=[bad, 5])


def test_the_same_question_is_answered_once(env):
    ask = {"runs": ["m1", "m2"], "where": ["distance_m < 40"], "split": "distance"}
    first, again = env.post("scenarios", **ask), env.post("scenarios", **ask)
    assert not first["cached"] and again["cached"] and env.starts() == 1 and set(first) == {"answer", "seconds", "cached", "synthetic"}
    for n, other in enumerate(({"runs": ["m2", "m1"]}, {"at": "equal"}, {"edges": [0, 20]}, {"case": {"run": 0, "band": None}}, {"case": {"run": 0, "band": 1}}, {"split": "none"}), 2):
        assert not env.post("scenarios", **{**ask, **other})["cached"] and env.starts() == n


def test_a_matching_without_the_far_boxes_is_refused_with_its_fix(env):
    widen(env.store, "m1", distances=(2,))
    with pytest.raises(DistanceMissing) as e:
        env.post("scenarios", runs=["m2", "m1"])
    assert e.value.details == {"match": [{"index": 1, "match_set_id": "m1"}], "distances": []} and env.starts() == 0


def test_a_matching_without_any_class_is_made_again_with_the_rules_of_the_module(env):
    widen(env.store, "m2", any_class=False)                       # its own rules would leave out "any class" again
    with pytest.raises(DistanceMissing) as e:
        env.post("scenarios", runs=["m2", "m1"])
    (only,) = e.value.details["match"]
    assert set(only) == {"index", "run_id"} and only["index"] == 0 and env.starts() == 0

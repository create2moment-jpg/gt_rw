"""The "why" breakdown in the workbench: the request is checked, the arguments of the command are exact, the answer is kept. The module is
the stand-in of test_sensor_state_metrics (it echoes its arguments)."""
from __future__ import annotations

import pytest
from gtdebug_backend.api.errors import BadRequest
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.settings import registry as REG
from test_sensor_state_metrics import Env


@pytest.fixture()
def env(tmp_path, monkeypatch):
    e = Env(tmp_path, monkeypatch)
    monkeypatch.setattr(CLI, "WHY", (str(tmp_path / "fake.py"),))
    monkeypatch.setattr(CLI, "TURNING", (str(tmp_path / "fake.py"),))
    monkeypatch.setattr(CLI, "GT_QUALITY", (str(tmp_path / "fake.py"),))
    yield e
    REG.set_registry(e.prev)


def test_the_arguments_of_the_command(env):
    a = env.post("why", runs=["m2"], text="class = 'PassengerCar' AND distance_m < 40", kind="misses", score=0.5, distance=1, label_kind="auto", list="score_low")["answer"]["args"]
    assert a == [f"--store={env.store}", "--run=m2", "--kind=misses", "--distance=1.0", "--json", "--score=0.5", "--where=class = 'PassengerCar'", "--where=distance_m < 40",
                 "--label-kind=auto", "--list=score_low"]
    a = env.post("why", runs=["m1", "m2"])["answer"]["args"]
    assert a[1:3] == ["--run=m1", "--run=m2"] and "--kind=both" in a and not any(x.startswith("--where") for x in a)


@pytest.mark.parametrize("doc", [{"runs": []}, {"runs": ["m1", "m1"]}, {"runs": ["nope"]}, {"runs": ["m1"], "kind": "all"}, {"runs": ["m1"], "score": 3},
                                 {"runs": ["m1"], "distance": "2"}, {"runs": ["m1"], "label_kind": "a' OR 'b"}, {"runs": ["m1"], "list": "a; b"}, {"runs": ["m1"], "list": 5},
                                 {"runs": ["m1"], "text": "SELECT 1 FROM label_v"}, {"runs": ["m1"], "store": "C:/x"}, {"runs": ["m1"], "client": "a b"}])
def test_a_request_that_makes_no_sense_starts_nothing(env, doc):
    with pytest.raises(BadRequest):
        env.post("why", **doc)
    assert env.starts() == 0


def test_the_same_question_is_answered_once(env):
    first = env.post("why", runs=["m1"], text="distance_m < 40")
    again = env.post("why", runs=["m1"], text="distance_m < 40")
    assert not first["cached"] and again["cached"] and env.starts() == 1
    env.post("why", runs=["m1"], text="distance_m < 40", list="never_found_both")
    assert env.starts() == 2


def test_the_ground_truth_check_needs_no_run_and_is_kept(env):
    assert env.post("gt_quality")["answer"]["args"] == [f"--store={env.store}", "--json"]
    assert env.post("gt_quality")["cached"] and env.starts() == 1
    with pytest.raises(BadRequest):
        env.post("gt_quality", runs=["m1"])


def test_the_turn_error_check_is_asked_for_one_run_and_kept(env):
    first = env.post("turning", runs=["m2"], label_kind="manual")
    assert first["answer"]["args"] == [f"--store={env.store}", "--run=m2", "--json", "--label-kind=manual"]
    assert env.post("turning", runs=["m2"], label_kind="manual")["cached"] and env.starts() == 1
    for doc in ({"runs": ["m1", "m2"]}, {"runs": ["nope"]}, {"runs": ["m1"], "text": "distance_m < 4"}, {"runs": ["m1"], "label_kind": "a' OR 'b"}):
        with pytest.raises(BadRequest):
            env.post("turning", **doc)
    assert env.starts() == 1

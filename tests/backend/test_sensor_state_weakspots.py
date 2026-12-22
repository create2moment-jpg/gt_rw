"""The weak spot finder in the workbench: the request is checked, the arguments of the command are exact, the answer is kept. The module is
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
    monkeypatch.setattr(CLI, "WEAKSPOTS", (str(tmp_path / "fake.py"),))
    yield e
    REG.set_registry(e.prev)


def test_the_arguments_of_the_command(env):
    a = env.post("weakspots", runs=["m2"], kind="misses", top=5, score=0.5, distance=1, label_kind="auto")["answer"]["args"]
    assert a == [f"--store={env.store}", "--run=m2", "--kind=misses", "--top=5", "--distance=1.0", "--json", "--score=0.5", "--label-kind=auto"]
    a = env.post("weakspots", runs=["m1", "m2"])["answer"]["args"]
    assert a[1:3] == ["--run=m1", "--run=m2"] and "--kind=both" in a and "--top=10" in a


@pytest.mark.parametrize("doc", [{"runs": []}, {"runs": ["m1", "m1"]}, {"runs": ["nope"]}, {"runs": ["m1"], "kind": "all"}, {"runs": ["m1"], "top": 0}, {"runs": ["m1"], "top": True},
                                 {"runs": ["m1"], "score": 3}, {"runs": ["m1"], "distance": "2"}, {"runs": ["m1"], "label_kind": "a' OR 'b"}, {"runs": ["m1"], "store": "C:/x"},
                                 {"runs": ["m1"], "client": "a b"}])
def test_a_request_that_makes_no_sense_starts_nothing(env, doc):
    with pytest.raises(BadRequest):
        env.post("weakspots", **doc)
    assert env.starts() == 0


def test_the_same_question_is_answered_once(env):
    first = env.post("weakspots", runs=["m1"])
    again = env.post("weakspots", runs=["m1"])
    assert not first["cached"] and again["cached"] and env.starts() == 1
    env.post("weakspots", runs=["m1"], top=3)
    assert env.starts() == 2

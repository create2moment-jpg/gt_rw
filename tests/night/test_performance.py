"""The performance report (performance.py) and the functions behind the stages (stage_functions.py). The last test needs a python with Lightning."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import performance as PF  # pyrefly: ignore[missing-import]
import profile_run as PR  # pyrefly: ignore[missing-import]
import stage_functions as SF  # pyrefly: ignore[missing-import]

TOOLS = Path(PF.__file__).resolve().parent
SAVER = "[Callback]BoxSaver.on_predict_batch_end"
SETTINGS = {"batch": 8, "workers": 5, "lean": True, "chunk": 25}


def seen(wait: float = 10, copy: float = 10, model: float = 130, saver: float = 300, **more: Any) -> dict[str, Any]:
    """A profile of 200 batches; half of the time in the saver is a wait for single values."""
    whole = wait + copy + model + saver + 50
    return {"counted": 200, "batch_ms": whole, "stages_ms": {"[_PredictionLoop]." + PR.NEXT: wait, "x." + PR.TO_GPU: copy, PR.MODEL: model, SAVER: saver}, "blocks_ms": {"encoder": 90, "head": 40, "unused": None},
            "rows_ms": [[i * whole / 1000, whole, wait, model + copy] for i in range(200)], "thread_s": whole / 1000 * 200 * 0.9, "trainer_s": 60.0, "ready_s": 100.0,
            "functions": {"looks": 9000, "seconds": 100, "late_share": 0.01, "error": "", "stages": [
                [SAVER, 0, [["model project/a/saver.py:BoxSaver.on_predict_batch_end", 10, [["model project/a/saver.py:BoxSaver.decode", 20, [["~Tensor.item", 30, []]]]]]]],
                ["[_PredictionLoop]." + PR.NEXT, 0, [["~queue.py:Queue.get", 2, []]]]]}, **more}


def doc_of(kind: str = "rehearsal", gpu: float | None = 27, trials: dict[str, Any] | None = None, **times: Any) -> dict[str, Any]:
    inside = PF.look_inside(seen(**times), 8, data_from="disk", load={"gpu_pct": gpu, "main_cores": 1.0}, series=[[2.0, 27, 1.0, 3.1, 35.0]], rate=17.0)
    return PF.document(kind, "v1", SETTINGS, inside=inside, trials=trials)


def test_the_slow_function_is_named_with_the_exact_time_of_its_stage() -> None:
    d = doc_of()
    assert d["answer"]["limit"] == "main" and d["answer"]["sure"] and "BoxSaver.decode (saver.py), 50 % of the time" in d["answer"]["sentence"]
    stage = d["functions"]["tree"][0]
    assert stage["total_ms"] == 300 and stage["self_ms"] == 0 and stage["children"][0]["self_ms"] == 50 and stage["children"][0]["children"][0]["total_ms"] == 250
    first, second = d["functions"]["top"][:2]
    assert (first["ms"], first["call"], first["call_ms"]) == (250, "Tensor.item", 150) and second["ms"] == 50, "own time, each once"
    assert not [f for f in d["functions"]["top"] if "Queue" in f["name"]], "waiting for data is no work"
    assert sum(s["ms"] for s in d["batch"]["stages"]) == d["speed"]["batch_ms"] == 500
    assert "BoxSaver.decode" in d["next"][-1]["text"] and "Tensor.item" in d["next"][-1]["text"] and d["next"][-1]["set"] is None


def test_the_capacities_and_not_a_gain_that_the_loaders_would_not_allow() -> None:
    who = {c["who"]: c for c in doc_of()["capacity"]}
    assert who["loaders"]["at_least"] and who["loaders"]["frames_s"] == 16.0, "nobody knows how fast the loaders could be while the main process is slow"
    assert who["main"] == {"who": "main", "frames_s": 16.3, "at_least": False} and who["gpu"]["frames_s"] == 59.3
    slow = doc_of(wait=500)
    who = {c["who"]: c for c in slow["capacity"]}
    assert slow["answer"]["limit"] == "loaders" and not who["loaders"]["at_least"] and who["main"]["frames_s"] > 2 * who["loaders"]["frames_s"]
    assert slow["next"][0]["set"] == {"NIGHT_MODE": "tune"}


def test_what_is_not_sure_is_said() -> None:
    growing = [[i, 500.0, 0.0 if i < 100 else 100.0, 140.0] for i in range(200)]
    d = doc_of(rows_ms=growing)
    assert not d["answer"]["sure"] and "still growing" in d["answer"]["doubts"][0] and d["capacity"][0]["at_least"]
    assert "could not be read" in " ".join(doc_of(gpu=None)["answer"]["doubts"]) and len(doc_of(gpu=None)["capacity"]) == 2
    f = seen()["functions"] | {"late_share": 0.4}
    assert "40 % of the time the functions could not be seen" in doc_of(functions=f)["answer"]["doubts"][0]
    assert doc_of(gpu=90)["answer"]["limit"] == "gpu"
    assert "The GPU computes about 343 of its 900 ms; the rest is code" in doc_of(model=900)["answer"]["sentence"], "a long step is not a busy GPU"
    assert "functions" not in doc_of(functions=None) and doc_of(functions=None)["answer"]["limit"] == "main"
    assert PF.look_inside({"counted": 0, "batch_ms": 0}, 8, data_from="disk") == {}


def test_a_night_without_the_profiler_shows_its_parts_and_the_starts() -> None:
    timing = {"startup_s": 100, "warmup_s": 10, "predict_s": 110, "write_s": 5, "rest_s": 5, "total_s": 230, "gpu_pct": 27, "main_cores": 1.0, "cpu_cores": 3.0, "machine_cores": 3.5}
    chunks = {f"c{i:03d}": {"status": "done", "frames": 1650, "recordings": 24, "batch": 8, "timing": dict(timing)} for i in range(5)}
    d = PF.document("night", "v1", SETTINGS, parts=PF.parts_of(chunks), said="The GPU waits.", left_out="off")
    assert d["speed"] == {"frames_s": 15.0, "gpu_pct": 27} and d["answer"]["sentence"] == "The GPU waits." and not d["answer"]["sure"]
    assert d["next"][0]["set"] == {"NIGHT_CHUNK": "100"} and d["next"][-1]["set"] == {"NIGHT_MODE": "rehearse", "RUN_PROFILER": "short"}
    json.dumps(d)


def test_long_runs_stay_small(tmp_path: Path) -> None:
    rows = PF.binned([[float(i), None, 2.0] for i in range(5000)])
    assert len(rows) <= PF.POINTS and rows[0] == [10.0, None, 2.0]
    assert PF.save(doc_of(), "") is None
    path = PF.save(doc_of(), str(tmp_path))
    assert path and path.name == "performance.json" and path.stat().st_size < 50_000 and [p.name for p in path.parent.iterdir()] == ["performance.json"]


# ---------------------------------------------------------------- the functions
def burn(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_the_functions_of_the_open_stage_are_seen() -> None:
    now = ["first"]
    f = SF.Functions(lambda: now[0])
    f.start()
    burn(0.5)
    now[0] = "second"
    time.sleep(0.5)
    f.stop()
    doc = f.document()
    stages = {name: kids for name, _s, kids in doc["stages"]}
    assert not doc["error"] and doc["looks"] > 10 and set(stages) == {"first", "second"}
    assert "test_performance.py:burn" in json.dumps(stages["first"]) and "~time.sleep" in json.dumps(stages["second"]) and "~time.sleep" not in json.dumps(stages["first"])
    assert not [t for t in threading.enumerate() if t.name == "evaluator-functions"]


def test_a_late_look_is_not_charged_to_what_it_sees_and_the_tree_stays_small() -> None:
    clock = iter([0.0, 1.0, 1.01])
    f = SF.Functions(lambda: "s", clock=lambda: next(clock))  # the third look ends the clock: an error, which only switches it off
    f._run()
    (stage,) = f.document()["stages"]
    kids = {k: s for k, s, _c in stage[2]}
    assert f.error == "StopIteration" and kids[SF.NOT_SEEN] == pytest.approx(1 - 2 * SF.INTERVAL_S) and f.document()["late_share"] > 0.9
    g = SF.Functions(lambda: "s")
    for i in range(3 * SF.MAX_NODES):
        g.add("s", ("a", f"f{i}"), 0.001)
    assert g.nodes <= SF.MAX_NODES + 5 and g.root.total() == pytest.approx(3 * SF.MAX_NODES * 0.001)


@pytest.mark.skipif(not importlib.util.find_spec("pytorch_lightning"), reason="needs a python with Lightning")
@pytest.mark.parametrize("flags", [(), ("spawn",)])
def test_the_real_lightning_shows_the_functions_and_ends_by_time(tmp_path: Path, flags: tuple[str, ...]) -> None:
    out = tmp_path / "p.json"
    small = Path(__file__).with_name("lightning_evaluator.py")
    r = subprocess.run([sys.executable, "-B", str(TOOLS / "profile_run.py"), str(small), str(tmp_path / "pred.txt"), "long", *flags],
                       env={**os.environ, PR.ENV_OUT: str(out), PR.ENV_SECONDS: "3"}, capture_output=True, text=True, timeout=300, check=False, cwd=tmp_path)
    assert r.returncode == 0 and out.is_file(), r.stdout + r.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["functions"] and not doc["functions"]["error"] and 3000 <= doc["counted"] * doc["batch_ms"] < 3300 and len(doc["rows_ms"]) == doc["counted"], doc
    assert len((tmp_path / "pred.txt").read_text().splitlines()) == 200, "the predictions go on after the report"
    d = PF.document("rehearsal", "v1", SETTINGS, inside=PF.look_inside(doc, 1, data_from="disk"))
    tree = {t["name"]: json.dumps(t) for t in d["functions"]["tree"]}
    assert "Slow.forward" in tree["model"] and "Metrics.update" in tree["the project's metrics, per batch"], tree
    assert "profile_run.py" not in json.dumps(tree) and "pytorch_lightning/loops" not in json.dumps(tree)
    assert any("on_predict_batch_end" in f["name"] for f in d["functions"]["top"]), d["functions"]["top"]

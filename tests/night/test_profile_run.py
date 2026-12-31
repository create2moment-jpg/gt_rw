"""The run time profiler of a part (profile_run.py). The first tests need a python with Lightning: this one, or NIGHT_TEST_LIGHTNING_PYTHON."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import profile_run as PR  # pyrefly: ignore[missing-import]
from test_overnight import drive, state

TOOLS = Path(PR.__file__).resolve().parent
PYTHON = os.environ.get("NIGHT_TEST_LIGHTNING_PYTHON") or (sys.executable if importlib.util.find_spec("pytorch_lightning") else "")
needs_lightning = pytest.mark.skipif(not PYTHON, reason="needs a python with Lightning")
SMALL = str(Path(__file__).with_name("lightning_evaluator.py"))


def run(tmp: Path, *flags: str, profiled: bool = True) -> tuple[subprocess.CompletedProcess[str], str, dict]:
    pred, prof = tmp / f"pred{profiled}.txt", tmp / "profile.json"
    cmd = [PYTHON, "-B", *([str(TOOLS / "profile_run.py")] if profiled else []), SMALL, str(pred), *flags]
    r = subprocess.run(cmd, env={**os.environ, PR.ENV_OUT: str(prof)}, capture_output=True, text=True, timeout=300, check=False, cwd=tmp)
    return r, pred.read_text(encoding="utf-8") if pred.is_file() else "", json.loads(prof.read_text(encoding="utf-8")) if prof.is_file() else {}


@needs_lightning
@pytest.mark.parametrize("flag", ["", "compiled", "spawn"])
def test_the_slow_stage_and_block_are_found_and_the_predictions_stay(tmp_path: Path, flag: str) -> None:
    flags = [flag] if flag else []
    plain, wanted, _ = run(tmp_path, *flags, profiled=False)
    r, got, doc = run(tmp_path, *flags)
    assert plain.returncode == r.returncode == 0, r.stderr[-3000:]
    assert got == wanted and len(got.splitlines()) == 40, "the predictions are the same to the last digit"
    assert "PROFILER: on" in r.stdout and "switched off" not in r.stdout, r.stdout
    rows = {k: ms for k, ms, _pct in PR.shares(doc)}
    assert PR.shares(doc)[0][0] == "model" and 29 < rows["model"] < 60, rows
    assert 9 < rows["the project's metrics, per batch"] < 25 and rows["rest of the predict step (state of the sequences)"] < 5, rows
    assert 4 < rows["BBox3DPredictionAndGroundtruthSaver: decoding and collecting the boxes"] < 20, rows
    assert abs(sum(rows.values()) - doc["batch_ms"]) < 0.5, "nothing is counted twice"
    assert doc["blocks_ms"]["encoder"] >= doc["blocks_ms"]["encoder.1"] > 29 > doc["blocks_ms"]["head"], doc["blocks_ms"]
    assert doc["blocks_ms"]["unused"] is None and (doc["blocks_ms"]["head.inside"] is None) == (flag == "compiled")
    text = PR.report(doc, "part 1")
    assert "Most time per batch: model" in text and "Not measured" in text and "unused" in text
    assert "secret" not in text + json.dumps(doc), "what a callback says about itself may hold paths"


@needs_lightning
def test_few_batches_and_a_run_that_fails(tmp_path: Path) -> None:
    r, got, doc = run(tmp_path, "short")
    assert r.returncode == 0 and len(got.splitlines()) == 12
    assert "too few batches" in PR.headline(doc) and "too few batches" in PR.report(doc, "p").lower()
    r, _got, _doc = run(tmp_path, "crash")
    assert r.returncode == 1 and "no memory for this" in r.stderr, "the evaluator's own error is what is seen"


def test_without_lightning_the_script_runs_as_always(tmp_path: Path) -> None:
    (tmp_path / "pytorch_lightning.py").write_text("raise ImportError('x')", encoding="utf-8")
    script = tmp_path / "evaluate.py"
    script.write_text("import sys\nprint(__name__, sys.argv[1:], sys.path[0])\nraise SystemExit(3)", encoding="utf-8")
    r = subprocess.run([sys.executable, "-B", str(TOOLS / "profile_run.py"), str(script), "--a", "1"], env={**os.environ, PR.ENV_OUT: str(tmp_path / "p.json"),
                       "PYTHONPATH": str(tmp_path)}, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 3 and "PROFILER: not possible here (ImportError)" in r.stdout
    assert f"__main__ ['--a', '1'] {tmp_path}" in r.stdout


def test_a_short_look_ends_and_leaves_the_evaluator_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    now, waits = [0.0], [0]
    monkeypatch.setenv(PR.ENV_SECONDS, "30")
    w = PR.Watch(str(tmp_path / "p.json"), 0.0, lambda: now[0])
    monkeypatch.setattr(w, "wait", lambda: waits.__setitem__(0, waits[0] + 1))
    monkeypatch.setattr(w, "_look_at_functions", lambda: None)
    gpu_stage = "x." + PR.STEP
    seen = []
    for _ in range(PR.BLOCKS_TO + 60):
        for name in ("x" + PR.NEXT, gpu_stage):
            w.guard(w.start, name)
            now[0] += 1
            w.guard(w.stop, name)
        seen.append(waits[0])
    doc = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert 30 <= doc["counted"] * doc["batch_ms"] / 1000 < 34 and capsys.readouterr().out.count("PROFILER: done after 30 s") == 1
    assert seen[-1] == seen[-20] > 0 and not w._block_hooks, "after the look nothing waits for the GPU"


def test_an_error_in_the_profiler_switches_it_off(capsys: pytest.CaptureFixture[str]) -> None:
    w = PR.Watch("nowhere", 0.0)
    w.guard(lambda: (_ for _ in ()).throw(OSError("/a/path")))
    w.guard(lambda: pytest.fail("it is off"))
    assert "switched off (OSError)" in (out := capsys.readouterr().out) and "/a/path" not in out


def test_nested_stages_are_counted_once() -> None:
    now = [0.0]
    s = PR.Stages(lambda: now[0])
    for i in range(PR.BLOCKS_TO + 4):  # each batch: 1 s for data, 5 s of which 3 inside, 2 s nothing
        for name, seconds, begins in (("x.predict_next", 0, True), ("x.predict_next", 1, False), ("outer", 0, True), ("inner", 1, True), ("inner", 3, False),
                                      ("outer", 1, False)):
            now[0] += seconds
            (s.start if begins else s.stop)(name)
        now[0] += 2
        assert s.batch == i
    assert s.counted == 2 and s.whole == 16 and s.seconds == {"x.predict_next": 2, "outer": 4, "inner": 6}


# ---------------------------------------------------------------- the driver with the fake evaluator
def test_the_first_part_of_a_night_is_profiled_and_its_report_is_in_run_control(tmp_path: Path) -> None:
    r = drive(tmp_path, RUN_PROFILER="1", FAKE_PROFILE="ok", RUN_DIR=str(tmp_path / "run"))
    assert "night_c000: profile: most time per batch: waiting for the next batch (data loader), 61 % (122 of 200 ms); report: " in r.stdout, r.stdout[-3000:]
    chunks = state(tmp_path)["chunks"]
    assert [k for k, c in chunks.items() if c.get("profiled")] == ["night_c000"] and len(chunks) >= 2 and {c["status"] for c in chunks.values()} == {"done"}
    (report,) = (tmp_path / "run" / "report").glob("profile_*.txt")
    text = report.read_text(encoding="utf-8")
    assert "61.0%  waiting for the next batch" in text and "encoder" in text and "head" in text
    # switched off for the second start: the same night goes on, nothing is evaluated again
    again = drive(tmp_path)
    assert "done in" not in again.stdout and "profile" not in again.stdout, again.stdout[-3000:]


def test_a_short_look_is_asked_for_in_the_first_part_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import overnight as OV  # pyrefly: ignore[missing-import]

    for value, want in {"": (False, 0), "0": (False, 0), "basic": (False, 0), "short": (True, PR.SHORT_S), "full": (True, 0), "1": (True, 0)}.items():
        monkeypatch.setenv("RUN_PROFILER", value)
        s = OV.settings_from_env(False)
        assert (s.profiler, s.profile_s) == want
        monkeypatch.setenv("RUN_DIR", "x")
        assert (OV.facts_profile() is not None) is (value in ("1", "full")), "the facts are measured by the full one only"
    monkeypatch.setenv("RUN_PROFILER", "everything")
    with pytest.raises(SystemExit, match="use basic, short or full"):
        OV.profiling()


def test_a_part_that_fails_with_the_profiler_runs_once_more_without(tmp_path: Path) -> None:
    r = drive(tmp_path, RUN_PROFILER="1", FAKE_PROFILE="crash")
    chunks = state(tmp_path)["chunks"]
    assert r.stdout.count("once more without the profiler") == 1 and {c["status"] for c in chunks.values()} == {"done"}, r.stdout[-3000:]
    assert not [c for c in chunks.values() if c.get("profiled")]


def test_a_python_without_lightning_says_so_and_the_part_counts(tmp_path: Path) -> None:
    if importlib.util.find_spec("pytorch_lightning"):
        pytest.skip("this python has Lightning")
    r = drive(tmp_path, RUN_PROFILER="1")
    assert "PROFILER: not possible here" in r.stdout and "profile: the profiler wrote nothing" in r.stdout, r.stdout[-3000:]
    assert {c["status"] for c in state(tmp_path)["chunks"].values()} == {"done"}

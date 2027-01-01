"""The overnight driver with a fake evaluator on the small real sample (read only). Slow parts run once per scenario."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
DRIVER = WS / "tools" / "sensor_state" / "overnight.py"
FAKE = Path(__file__).with_name("fake_evaluator.py")
SAMPLE = Path(os.environ.get("NIGHT_TEST_SAMPLE", "C:/Users/aneesh/work/projects/collection/project/xtorch_usecases/tests/"
                              "xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy"))
pytestmark = pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")


def env_for(tmp: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NIGHT_", "FAKE_"))}
    pp = os.pathsep.join([str(WS / "modules" / "sensor_state" / "src"), str(WS / "modules" / "sensor_state_loomy" / "src"),
                          str(WS / "modules" / "sensor_state" / "tests")])
    env.update(NIGHT_DATA=str(SAMPLE), NIGHT_STORE=str(tmp / "store with space"), NIGHT_CHECKPOINT=str(tmp / "ck.ckpt"),
               NIGHT_SPLIT="TRAINING", NIGHT_DATASET_VERSION="1", NIGHT_BATCH="1", NIGHT_CHUNK="1", NIGHT_WORKERS="1",
               NIGHT_EVALUATOR=str(FAKE), NIGHT_EVAL_PYTHONPATH=pp, NIGHT_REFERENCE="", FAKE_STATE=str(tmp / "fake"),
               PYTHONPATH=pp, GTWB_SETTINGS_FILE=str(tmp / "own" / "settings.toml"), NIGHT_SS_PYTHON=sys.executable, NIGHT_EVAL_PYTHON=sys.executable)
    env.update(extra)
    return env


def drive(tmp: Path, *flags: str, **extra: str) -> subprocess.CompletedProcess[str]:
    (tmp / "ck.ckpt").write_bytes(b"checkpoint")
    return subprocess.run([sys.executable, "-I", "-B", str(DRIVER), *flags], env=env_for(tmp, **extra), capture_output=True, text=True,
                          timeout=900, check=False)


def state(tmp: Path) -> dict:
    return json.loads((Path(str(tmp / "store with space") + ".night") / "state.json").read_text(encoding="utf-8"))


def test_full_night_with_a_crash_a_missing_recording_and_a_resume(tmp_path):
    # the first chunk crashes once, the second loses its recording once: both are retried at the end and named nowhere as failed
    r0 = drive(tmp_path, "--check")
    assert r0.returncode == 0, r0.stdout + r0.stderr
    keys = [ln for ln in r0.stdout.splitlines() if "recordings with split hash" in ln]
    assert keys and "2 recordings" in keys[0]
    r = drive(tmp_path, FAKE_CRASH="0", FAKE_DROP="b", NIGHT_PROGRESS_S="1")
    assert r.returncode in (0, 1), r.stdout + r.stderr
    assert "2 recordings to compute" in r.stdout and " recordings done, about " in r.stdout and "% of the facts are written" in r.stdout, "building the facts takes an hour on real data and must not be silent"
    st = state(tmp_path)
    chunks = st["chunks"]
    assert len(chunks) >= 2
    assert all(c["status"] == "done" for k, c in chunks.items() if not k.endswith("_retry")) or any(k.endswith("_retry") for k in chunks)
    assert any(c["attempts"] == 2 for c in chunks.values()), "a failed chunk is retried once"
    store = Path(str(tmp_path / "store with space"))
    assert (store / "export" / "objects.parquet").is_file() and (store / "export" / "metrics.csv").is_file()
    assert (store / "export" / "report.html").is_file()
    assert (Path(str(store) + ".night") / "summary.txt").is_file()
    argv = json.loads(next((Path(str(store) + ".night") / "chunks").glob("*/argv.json")).read_text())
    assert argv[argv.index("--run_mode") + 1] == "long" and "run_mode=LONG" in argv and "visualization_config.enable_writer=False" in argv
    assert any(a.startswith("loomy_data_config.recordings={Usage.TEST: [") for a in argv) and "loomy_data_config.predict_usage=TRAINING" in argv
    log = (Path(str(store) + ".night") / "logs" / "build.log").read_text(encoding="utf-8")
    assert log.count('"event": "recording"') == 2 and '"seconds"' in log, "one line per finished recording"
    # resume: nothing is evaluated again
    marks = sorted(p.name for p in (tmp_path / "fake" / "marks").iterdir())
    r2 = drive(tmp_path)
    assert r2.returncode in (0, 1)
    assert "done in" not in r2.stdout, "finished chunks must not run again"
    assert sorted(p.name for p in (tmp_path / "fake" / "marks").iterdir()) == marks


def test_oom_is_retried_with_half_the_batch(tmp_path):
    said = tmp_path / "run"
    said.mkdir()
    r = drive(tmp_path, NIGHT_BATCH="2", NIGHT_CHUNK="2", FAKE_OOM="0", RUN_DIR=str(said))
    assert r.returncode == 0, "solved by the run itself: " + r.stdout + r.stderr
    end = r.stdout[r.stdout.index("==== RESULT"):]
    assert "WHAT WENT WRONG" not in end and "- night_c000: GPU out of memory" in end and end.strip().splitlines()[-1].startswith("EXIT CODE 0"), end
    assert json.loads((said / "outcome.json").read_text(encoding="utf-8"))["kind"] == "ok"
    chunks = state(tmp_path)["chunks"]
    assert len(chunks) == 1
    c = next(iter(chunks.values()))
    assert c["status"] == "done" and c["oom_retry"] and c["batch"] == 1


def test_rehearsal_uses_its_own_folders_and_prints_the_resolved_settings(tmp_path):
    r = drive(tmp_path, "--rehearse")
    assert r.returncode in (0, 1), r.stdout + r.stderr
    assert Path(str(tmp_path / "store with space") + "_rehearsal").is_dir()
    assert not (tmp_path / "store with space").exists()
    assert "bev_layout" in r.stdout and "rehearsal:" in r.stdout


def test_wrong_setting_stops_before_anything_runs(tmp_path):
    r = drive(tmp_path, NIGHT_DATASET_VERSION="latest")
    assert r.returncode == 2 and "must be a number" in r.stdout
    assert not (tmp_path / "store with space").exists()


def test_lost_tail_is_caught_up_with_batch_one_and_a_permanent_shortfall_is_named(tmp_path):
    # one chunk (batch 2): recording "0" loses its last frames only with batch > 1 (caught up), "b" always (named as fewer)
    r = drive(tmp_path, NIGHT_BATCH="2", NIGHT_CHUNK="2", FAKE_TAIL="0", FAKE_SHORT="b")
    assert r.returncode == 1 and "RESULT: finished, 1 warning" in r.stdout and "1 recording(s) lack" in r.stdout[r.stdout.index("WHAT WENT WRONG"):], r.stdout + r.stderr
    st = state(tmp_path)
    recs = next(iter(st["recs"].values()))
    by = {h[0]: v for h, v in recs.items()}
    assert by["0"]["status"] == "caught_up", recs
    assert by["b"]["status"] == "fewer" and by["b"]["missing"] > 0, recs
    catch = [k for k in st["chunks"] if "_catch" in k]
    assert catch, "a catch-up chunk ran"
    argv = json.loads((Path(str(tmp_path / "store with space") + ".night") / "chunks" / catch[0] / "argv.json").read_text())
    assert any(a.endswith("batch_size_val=1") or "batch_size_val=1" in a for a in argv)
    text = (Path(str(tmp_path / "store with space") + ".night") / "summary.txt").read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.startswith("RECORDINGS"))
    assert "1 caught up" in line and "1 with fewer" in line and "0 failed" in line, line


def test_complete_recordings_are_not_run_twice(tmp_path):
    r = drive(tmp_path, NIGHT_BATCH="2", NIGHT_CHUNK="2")
    assert r.returncode in (0, 1), r.stdout + r.stderr
    st = state(tmp_path)
    assert not [k for k in st["chunks"] if "_catch" in k]
    line = next(ln for ln in (Path(str(tmp_path / "store with space") + ".night") / "summary.txt").read_text(encoding="utf-8").splitlines()
                if ln.startswith("RECORDINGS"))
    assert "2 complete" in line, line


def test_a_second_model_goes_into_the_same_store_and_finished_recordings_are_kept(tmp_path):
    big = {"NIGHT_BATCH": "2", "NIGHT_CHUNK": "2"}
    assert drive(tmp_path, **big).returncode in (0, 1)
    b = tmp_path / "b.ckpt"
    b.write_bytes(b"another checkpoint")
    # the same run name with another checkpoint must not look finished
    r = drive(tmp_path, NIGHT_CHECKPOINT=str(b), **big)
    assert r.returncode == 2 and "NIGHT_RUN_NAME" in r.stdout and "ckpts" in r.stdout, r.stdout
    r = drive(tmp_path, NIGHT_CHECKPOINT=str(b), NIGHT_RUN_NAME="model_b", **big)
    assert r.returncode in (0, 1) and "done in" in r.stdout, r.stdout + r.stderr
    store = tmp_path / "store with space"
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in store.glob("runs/*/manifest.json")]
    assert {m["run_name"] for m in runs} == {"night", "nightly_model_b"} and len({m["checkpoint_sha256"] for m in runs}) == 2
    assert (store / "export" / "metrics.csv").is_file() and (store / "export" / "nightly_model_b" / "metrics.csv").is_file()
    # the same model again under a third name and with another batch: nothing is evaluated, the results stay
    r = drive(tmp_path, NIGHT_CHECKPOINT=str(b), NIGHT_RUN_NAME="again", NIGHT_BATCH="1", NIGHT_CHUNK="1")
    assert r.returncode in (0, 1) and "2 of 2 recordings have results" in r.stdout and "done in" not in r.stdout, r.stdout + r.stderr
    assert len(list(store.glob("runs/*/manifest.json"))) == len(runs)
    assert "matching was already done" in r.stdout and "WARNING" not in r.stdout, r.stdout
    kept = next(m["run_id"] for m in runs if m["run_name"] == "nightly_model_b")
    assert f'"run_id": "{kept}", "run_name": "nightly_again"' in r.stdout, "the summary names the stored run, so that its results can be opened"
    assert "2 recordings were already in the store" in (tmp_path / "store with space.night_again" / "summary.txt").read_text(encoding="utf-8")


def test_other_recordings_under_the_same_run_name_go_on(tmp_path):
    big = {"NIGHT_BATCH": "2", "NIGHT_CHUNK": "2"}
    assert drive(tmp_path, **big).returncode in (0, 1)
    p, st = Path(str(tmp_path / "store with space") + ".night") / "state.json", state(tmp_path)
    st["sig"]["hashes"] = "the set of last week"
    p.write_text(json.dumps(st), encoding="utf-8")
    r = drive(tmp_path, **big)
    assert r.returncode in (0, 1) and "the set of recordings changed" in r.stdout, r.stdout + r.stderr
    assert "2 of 2 recordings have results" in r.stdout and "done in" not in r.stdout, r.stdout


def test_a_rehearsal_with_another_batch_starts_clean(tmp_path):
    assert drive(tmp_path, "--rehearse").returncode in (0, 1)
    r = drive(tmp_path, "--rehearse", NIGHT_BATCH="2")
    assert r.returncode in (0, 1) and "starts clean" in r.stdout and "done in" in r.stdout, r.stdout + r.stderr


def test_only_the_front_camera_counts_and_a_wrong_name_is_said(tmp_path):
    # the facts of the first scenario are enough: read them from a rehearsal
    r = drive(tmp_path, "--rehearse", NIGHT_CAMERAS="no_such_camera")
    assert r.returncode in (0, 1) and "no calibrated camera named 'no_such_camera'" in r.stdout, r.stdout + r.stderr
    r = drive(tmp_path, "--rehearse")
    assert r.returncode in (0, 1) and "no calibrated camera" not in r.stdout, r.stdout + r.stderr
    store = Path(str(tmp_path / "store with space") + "_rehearsal")
    newest = max((json.loads(p.read_text(encoding="utf-8")) for p in store.glob("datasets/*/manifest.json")), key=lambda m: m["created_utc"])
    assert newest["files"]["object_camera"]["params"]["cameras"] == ["fc1"]


def test_doubled_data_is_never_imported_and_a_late_failure_and_missing_weights_are_said(tmp_path):
    # recording "0" comes twice (not imported, not tried again), the metrics fail after "b" was written (used), two weights are missing
    flags = {"FAKE_TWICE": "0", "FAKE_LATE": "b", "FAKE_MISSING_KEYS": "2", "NIGHT_PROJECT_METRICS": "1"}
    r = drive(tmp_path, **flags)
    assert r.returncode == 1, r.stdout + r.stderr
    st = state(tmp_path)
    by = {c["hashes"][0][0]: c for c in st["chunks"].values()}
    assert by["0"]["status"] == "failed" and by["0"]["mixed"] and by["0"]["attempts"] == 1 and not by["0"]["ingested"]
    assert by["b"]["status"] == "done" and by["b"]["late_failure"] and by["b"]["exit"] == 1 and by["b"]["ingested"]
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "store with space").glob("runs/*/manifest.json")]
    stored = {h[0] for m in runs for h in m["files"]["prediction"]["recordings"]}
    assert stored == {"b"}
    text = (Path(str(tmp_path / "store with space") + ".night") / "summary.txt").read_text(encoding="utf-8")
    assert "task_configs.<task>=null" in text and "the predictions are used" in text and "CHECKPOINT night: the checkpoint does not fit" in text
    assert r.stdout.count("WARNING night: the checkpoint does not fit") == 2, "once in the log, once in the summary, not per chunk"
    end = next(ln for ln in r.stdout.splitlines() if "STATUS finished" in ln)
    assert "WITH PROBLEMS" in end and "2 weights were not loaded" in end
    # the same command again: the same settings would give the same
    again = drive(tmp_path, **flags)
    assert again.returncode == 1 and "not evaluated again" in again.stdout, again.stdout + again.stderr
    assert {c["hashes"][0][0]: c["attempts"] for c in state(tmp_path)["chunks"].values()} == {"0": 1, "b": 1}
    # with the other task switched off it runs and is added
    fixed = drive(tmp_path, NIGHT_OVERRIDES="task_configs.gmd=null")
    assert fixed.returncode in (0, 1), fixed.stdout + fixed.stderr
    assert {c["hashes"][0][0]: c["status"] for c in state(tmp_path)["chunks"].values()} == {"0": "done", "b": "done"}


def test_a_recording_the_project_leaves_out_costs_one_retry_not_the_whole_chunk_on_every_start(tmp_path):
    config = tmp_path / "config.yaml"  # what the ground truth config asks for: both recordings have it
    config.write_text("loomy_data_config:\n  input_stream_configs:\n  - batch_key: CAMERA_FC1\n    data_loader_config:\n      input_columns:\n      - image_fc1\n"
                      "  - batch_key: ODOM\n    data_loader_config: {}\n  task_stream_configs:\n    sparse_detection:\n    - batch_key: boxes\n      data_loader_config:\n"
                      "        input_stream_name: label_dyo_ground_truth\n", encoding="utf-8")
    flags = {"NIGHT_BATCH": "2", "NIGHT_CHUNK": "2", "FAKE_LEAVE": "b", "FAKE_CONFIG": str(config)}
    r = drive(tmp_path, **flags)
    assert r.returncode == 1 and "the dataset does not explain it" in r.stdout, "the sample has all sensors: nothing may be explained away" + r.stdout
    end = r.stdout[r.stdout.index("==== RESULT: "):]
    assert end.startswith("==== RESULT: 1 of 2 sequences have results, 1 has none") and end.count("recordings missing") == 1 and "does not explain" not in end, "one sequence, named once: " + end
    st = state(tmp_path)
    first = next(c for k, c in st["chunks"].items() if not k.endswith("_retry"))
    assert first["status"] == "incomplete" and first["attempts"] == 2 and [h[0] for h in first["missing"]] == ["b"]
    again = drive(tmp_path, **flags)
    assert again.returncode == 1 and "evaluation: chunk" not in again.stdout and "retry of" not in again.stdout, again.stdout


def test_a_build_that_writes_nothing_says_so(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("overnight_progress_under_test", DRIVER)
    assert spec and spec.loader
    ov = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, ov)
    spec.loader.exec_module(ov)
    monkeypatch.setattr(ov, "QUIET_S", 0)
    n = ov.Night(ov.Settings(store=str(tmp_path / "s"), work=str(tmp_path / "w")))
    with ov.facts_progress(n, {"groups": [{"recordings_to_compute": 3}]}, 0.05):
        time.sleep(0.3)
    out = capsys.readouterr().out
    assert "3 recordings to compute" in out and "no recording finished yet" in out and "NOTHING new for" in out

"""The scene facts command (no model) on the small real sample (read only): the modes, a repeat, and the same facts as the night."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
TOOLS = WS / "tools" / "sensor_state"
SAMPLE = Path(os.environ.get("NIGHT_TEST_SAMPLE", "C:/Users/aneesh/work/projects/collection/project/xtorch_usecases/tests/"
                              "xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy"))
pytestmark = pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")


def load(name: str):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_facts(tmp: Path, mode: str, *extra: str, store: Path | None = None, data: Path = SAMPLE) -> subprocess.CompletedProcess[str]:
    pp = os.pathsep.join([str(WS / "modules" / "sensor_state" / "src"), str(WS / "modules" / "sensor_state_loomy" / "src")])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NIGHT_", "FACTS_"))}
    env["PYTHONPATH"] = pp
    cmd = [sys.executable, "-I", "-B", str(TOOLS / "scene_facts.py"), "--mode", mode, "--data", str(data), "--store", str(store or tmp / "store"),
           "--split", "TRAIN", "--dataset-version", "1", "--workers", "1", "--progress-every", "1", *extra]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900, check=False)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("facts")
    return tmp, run_facts(tmp, "build")


def test_the_profiler_looks_at_the_build_and_its_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("RUN_PROFILER", "1")
    r = run_facts(tmp_path, "build", "--workers", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "facts: profile: Most time" in r.stdout and "report: report/facts/profile.txt" in r.stdout, r.stdout
    doc = json.loads((tmp_path / "run" / "report" / "facts" / "profile.json").read_text(encoding="utf-8"))
    assert doc["finished"] and doc["program"] == "python -m sensor_state" and any("sensor_state" in row["name"] for row in doc["workers_our_code"])


def test_check_writes_nothing_and_says_the_plan(tmp_path):
    r = run_facts(tmp_path, "check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 sequences found" in r.stdout and "2 still to compute" in r.stdout and "nothing was written" in r.stdout
    assert "next: run again with 'build' (Run Control: Build now)" in r.stdout
    assert list(tmp_path.iterdir()) == []


def test_try_goes_to_the_rehearsal_store_and_leaves_the_real_one_alone(tmp_path):
    r = run_facts(tmp_path, "try", "--sequences", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sequences done: 1 of 1" in r.stdout and "failed: none" in r.stdout and "unknown values" in r.stdout
    assert (tmp_path / "store_rehearsal" / "catalog").is_dir() and not (tmp_path / "store").exists()


def test_build_reports_and_a_repeat_computes_nothing(built):
    tmp, r = built
    assert r.returncode == 0, r.stdout + r.stderr
    for line in ("sequences done: 2 of 2", "failed: none", "size of the store:", "time:", "unknown values", "next:"):
        assert line in r.stdout, line
    use = json.loads(next(x for x in r.stdout.splitlines() if "SCENE_FACTS_USE " in x).split("SCENE_FACTS_USE ", 1)[1])
    assert use == {"store": str(tmp / "store"), "data": str(SAMPLE), "split": "train"}
    again = run_facts(tmp, "build")
    assert again.returncode == 0 and "nothing to compute" in again.stdout, again.stdout
    check = run_facts(tmp, "check")
    assert check.returncode == 0 and "next: nothing to build" in check.stdout, check.stdout


def test_the_night_finds_the_facts_and_computes_nothing_again(built, monkeypatch):
    tmp, r = built
    assert r.returncode == 0, r.stdout + r.stderr
    ov = load("overnight")
    for k, v in dict(NIGHT_DATA=str(SAMPLE), NIGHT_STORE=str(tmp / "store"), NIGHT_SPLIT="TRAINING", NIGHT_DATASET_VERSION="1", NIGHT_WORKERS="1",
                     NIGHT_SS_PYTHON=sys.executable, NIGHT_CHECKPOINT="x").items():
        monkeypatch.setenv(k, v)
    s = ov.settings_from_env(False)
    n = ov.Night(s)
    hashes, why = ov.doctor_keys(s, n)
    assert len(hashes) == 2, why
    assert ov.build_facts(n, hashes, ov.facts_workers(s)) == 0
    doc = json.loads((n.work / "ss_build.json").read_text(encoding="utf-8"))
    assert doc["result"]["status"] == "nothing_to_do", doc


def test_the_same_settings_give_the_same_arguments(monkeypatch):
    monkeypatch.delenv("NIGHT_CAMERAS", raising=False)
    ov, sf = load("overnight"), load("scene_facts")
    a = sf.argparse.Namespace(mode="build", data="D", store="S", split="VAL", dataset_name="dyo_ground_truth", dataset_version="14", labels="auto",
                              groups="", workers="3", python="")
    s1 = sf.settings_from_args(a)
    s2 = ov.Settings(data="D", store="S", split="VALIDATION", reader_split="val", dataset_version="14", cameras="fc1", workers="3")
    assert ov.facts_build_args(s1, "r.txt", "3") == ov.facts_build_args(s2, "r.txt", "3")
    assert ov.doctor_args(s1) == ov.doctor_args(s2)
    s1.groups = ["object_motion"]
    assert "build.facts=[\"object_motion\"]" in ov.facts_build_args(s1, "r.txt", "3")
    assert "build.facts" not in " ".join(ov.facts_build_args(s2, "r.txt", "3"))


def test_groups_are_checked_and_wrong_places_are_refused(tmp_path):
    sf = load("scene_facts")
    assert sf.parse_groups("") == [] and sf.parse_groups("all") == []
    assert sf.parse_groups("object_radar, object_lidar") == ["object_radar", "object_lidar"]
    with pytest.raises(ValueError, match="unknown fact group"):
        sf.parse_groups("object_radr")
    r = run_facts(tmp_path, "check", store=SAMPLE / "new_store")
    assert r.returncode == 2 and "must not be inside the dataset folder" in r.stdout
    r = run_facts(tmp_path, "check", data=tmp_path / "missing")
    assert r.returncode == 2 and "not a folder" in r.stdout
    r = run_facts(tmp_path, "build", "--sequences", "0")
    assert r.returncode == 2 and "whole number" in r.stdout
    assert not (SAMPLE / "new_store").exists()


# ---- a multi-task dataset (release_multitask): other label stream, several rows per drive, drives without labelled objects
RELEASE = SAMPLE.parent / "release_multitask"
needs_release = pytest.mark.skipif(not (RELEASE / "train" / "dataset").is_dir(), reason="the small release sample is not here")


@needs_release
def test_a_multi_task_dataset_uses_its_own_labels_and_only_labelled_sequences(tmp_path):
    r = run_facts(tmp_path, "build", "--dataset-name", "release_multitask", "--sequences", "1", data=RELEASE)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "labels: label_dyo, 5 sequences have labelled objects (8 are labelled for other tasks only" in r.stdout
    line = next(x for x in r.stdout.splitlines() if "labelled objects in the store:" in x)
    assert line.endswith(": 544 in 10 frames") and "SCENE_FACTS_USE " in r.stdout      # the first one of the player's list, not of the key order


def test_the_labels_are_chosen_from_what_the_dataset_has():
    ov = load("overnight")
    s = ov.Settings()
    keys, note = ov.use_labels(s, ["a", "b", "c"], {"label_dyo": ["b"], "label_dyo_ground_truth": []})
    assert keys == ["b"] and s.label_stream == "label_dyo" and "2 are labelled for other tasks" in note
    keys, note = ov.use_labels(s, ["a", "b"], {"label_dyo": ["b"], "label_dyo_ground_truth": ["a", "b"]})   # the default wins
    assert keys == ["a", "b"] and s.label_stream == "" and "left out" not in note
    s.labels = "label_dyo"   # chosen: it wins over the default, and a dataset without it is an error
    keys, note = ov.use_labels(s, ["a", "b"], {"label_dyo": ["b"], "label_dyo_ground_truth": ["a", "b"]})
    assert keys == ["b"] and s.label_stream == "label_dyo" and "(chosen)" in note
    keys, note = ov.use_labels(s, ["a"], {"label_dyo": [], "label_dyo_ground_truth": ["a"]})
    assert keys == [] and "it has: label_dyo_ground_truth" in note
    s.labels = "auto"
    keys, note = ov.use_labels(s, ["a"], {"label_dyo": [], "label_dyo_ground_truth": []})
    assert keys == [] and "no sequence of this dataset has labelled objects" in note


def test_a_store_without_objects_is_not_called_finished(tmp_path, capsys):
    load("overnight")
    sf = load("scene_facts")
    s = sf.ov.Settings()
    s.store, s.work = str(tmp_path / "store"), str(tmp_path / "work")
    (tmp_path / "store" / "datasets" / "x").mkdir(parents=True)
    (tmp_path / "store" / "datasets" / "x" / "manifest.json").write_text(json.dumps({"files": {"object": {"rows": 0}, "frame": {"rows": 0}}}), encoding="utf-8")
    assert sf.report(sf.ov.Night(s), "build", ["a"], {"problems": []}, 0, 1.0) == 1
    out = capsys.readouterr().out
    assert "NOTHING TO SHOW" in out and "SCENE_FACTS_USE" not in out


def test_the_form_names_of_the_splits_become_the_evaluators(monkeypatch):
    ov = load("overnight")
    for form, usage, folder in (("TRAIN", "TRAINING", "train"), ("VAL", "VALIDATION", "val"), ("TEST", "TEST", "test")):
        monkeypatch.setenv("NIGHT_SPLIT", form)
        s = ov.settings_from_env(False)
        assert (s.split, s.reader_split) == (usage, folder)


def test_a_note_about_labels_is_not_a_failure_and_a_failed_sequence_is(tmp_path, capsys):
    load("overnight")
    sf = load("scene_facts")
    s = sf.ov.Settings()
    s.store, s.work = str(tmp_path / "store"), str(tmp_path / "work")
    folder = tmp_path / "store" / "datasets" / "x"
    folder.mkdir(parents=True)
    doc = {"files": {"object": {"rows": 7}, "frame": {"rows": 2}}, "skipped_recordings": []}
    (folder / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    note = {"code": "LABEL_ID_SHARED", "where": "recording a", "text": "2 label(s) ..."}
    assert sf.report(sf.ov.Night(s), "build", ["a", "b"], {"problems": [note]}, 1, 1.0) == 0
    out = capsys.readouterr().out
    assert "failed: none" in out and "note: in 1 sequence(s) some labels share an id" in out and "SCENE_FACTS_USE" in out
    bad = {"code": "GROUP_FAILED", "where": "recording b, object", "text": "ValueError"}
    assert sf.report(sf.ov.Night(s), "build", ["a", "b"], {"problems": [note, bad]}, 1, 1.0) == 1
    assert "recording b, object: ValueError" in capsys.readouterr().out

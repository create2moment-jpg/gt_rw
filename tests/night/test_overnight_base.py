"""The night with NIGHT_BASE: the scene facts of another store are only read, and everything of the model is in its own results folder."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import SAMPLE, WS, drive, env_for

pytestmark = pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
FACTS = WS / "tools" / "sensor_state" / "scene_facts.py"
BIG = {"NIGHT_BATCH": "2", "NIGHT_CHUNK": "2"}


def build(tmp: Path, sequences: str = "") -> Path:
    """The scene facts of the sample (only the first N sequences) in a store with a space in its name."""
    base = tmp / "scene facts"
    r = subprocess.run([sys.executable, "-I", "-B", str(FACTS), "--mode", "build", "--data", str(SAMPLE), "--store", str(base), "--split", "TRAINING",
                        "--dataset-version", "1", "--sequences", sequences, "--workers", "1", "--python", sys.executable],
                       env=env_for(tmp), capture_output=True, text=True, timeout=900, check=False)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    return base


def listing(root: Path) -> dict[str, str]:
    """Every file and folder below ``root`` with the hash of its content."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "folder" for p in sorted(root.rglob("*"))}


def pin(results: Path) -> str:
    return json.loads((results / "link.json").read_text(encoding="utf-8"))["base"]["dataset_version"]


def test_two_models_each_in_its_own_folder_and_the_base_is_not_touched(tmp_path):
    base = build(tmp_path)
    before = listing(base)
    a, b = tmp_path / "results" / "model_a", tmp_path / "results" / "model_b"
    r = drive(tmp_path, "--check", NIGHT_BASE=str(base), NIGHT_STORE=str(a), **BIG)
    assert r.returncode == 0, r.stdout + r.stderr
    r = drive(tmp_path, "--rehearse", NIGHT_BASE=str(base), NIGHT_STORE=str(a), **BIG)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    trial = Path(str(a) + "_rehearsal")
    assert pin(trial) and (trial / "night" / "measure.json").is_file() and not (a / "runs").exists()
    r = drive(tmp_path, NIGHT_BASE=str(base), NIGHT_STORE=str(a), **BIG)
    assert r.returncode in (0, 1) and "RECORDINGS model_a: 2 complete" in r.stdout, r.stdout + r.stderr
    assert "facts from the read-only store" in r.stdout and "estimate" in r.stdout.lower(), r.stdout
    r = drive(tmp_path, NIGHT_BASE=str(base), NIGHT_STORE=str(b), **BIG)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    assert listing(base) == before, "the base is only read"
    for folder in (a, b):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("runs/*/manifest.json")]
        assert [m["run_name"] for m in runs] == [folder.name], "the folder names the model"
        assert list(folder.glob("matches/*/manifest.json")) and not list(folder.glob("datasets/*")) and not (folder / "compact").exists()
        assert (folder / "export" / folder.name / "metrics.csv").is_file() and (folder / "night" / "summary.txt").is_file()
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["model_a", "model_a_rehearsal", "model_b"], "nothing beside the folders"
    # again: nothing is evaluated, matched or built again
    r = drive(tmp_path, NIGHT_BASE=str(base), NIGHT_STORE=str(a), **BIG)
    assert r.returncode in (0, 1) and "done in" not in r.stdout and "matching was already done" in r.stdout, r.stdout
    assert listing(base) == before


def test_missing_sequences_stop_before_the_gpu_and_newer_facts_move_the_pin(tmp_path):
    base, results = build(tmp_path, "1"), tmp_path / "model_a"
    named = {"NIGHT_BASE": str(base), "NIGHT_STORE": str(results), **BIG}
    for flags in (("--check",), ()):
        r = drive(tmp_path, *flags, **named)
        assert r.returncode == 2 and "1 of 2 sequences have no scene facts" in r.stdout and "Build the scene facts first" in r.stdout, r.stdout + r.stderr
        assert not (tmp_path / "fake").exists(), "the evaluator did not run"
        assert not (results / "link.json").exists()
    # the folder is on the version with one sequence; the base then gets the other one
    env = env_for(tmp_path)
    old = json.loads(next(base.glob("datasets/*/manifest.json")).read_text(encoding="utf-8"))["dataset_version"]
    subprocess.run([sys.executable, "-m", "sensor_state", "link", "--store", str(results), "--base", str(base), "--dataset-version", old], env=env, check=True, capture_output=True)
    build(tmp_path)
    r = drive(tmp_path, **named)
    assert r.returncode in (0, 1) and f"moves from version {old[:8]}" in r.stdout, r.stdout + r.stderr
    assert pin(results) != old
    assert "scene facts: this results folder moves" in (results / "night" / "summary.txt").read_text(encoding="utf-8")


def test_wrong_folders_are_refused_and_nothing_is_written(tmp_path):
    base = tmp_path / "facts"
    (base / "catalog").mkdir(parents=True)
    (base / "store.json").write_text("{}", encoding="utf-8")
    before = listing(tmp_path)
    for results in (base, base / "model_a", tmp_path, Path(str(base) + "/../facts/x")):
        r = drive(tmp_path, NIGHT_BASE=str(base), NIGHT_STORE=str(results))
        assert r.returncode == 2 and "must be apart" in r.stdout and "Results folder" in r.stdout, r.stdout + r.stderr
    (tmp_path / "ck.ckpt").unlink()
    assert listing(tmp_path) == before
    r = drive(tmp_path, "--check", NIGHT_BASE=str(tmp_path / "nothing"), NIGHT_STORE=str(tmp_path / "model_a"))
    assert r.returncode == 2 and "no scene facts in" in r.stdout, r.stdout
    (tmp_path / "linked").mkdir()
    for name in ("store.json", "link.json"):
        (tmp_path / "linked" / name).write_text("{}", encoding="utf-8")
    r = drive(tmp_path, "--check", NIGHT_BASE=str(tmp_path / "linked"), NIGHT_STORE=str(tmp_path / "model_a"))
    assert r.returncode == 2 and "results folder of another model" in r.stdout, r.stdout
    r = drive(tmp_path, "--check", NIGHT_STORE=str(tmp_path / "linked"))   # a linked folder without its base
    assert r.returncode == 2 and "NIGHT_BASE" in r.stdout, r.stdout


@pytest.mark.skipif(os.name == "nt", reason="needs links")
def test_a_link_into_the_base_is_refused(tmp_path):
    base = tmp_path / "facts"
    base.mkdir()
    (base / "store.json").write_text("{}", encoding="utf-8")
    (tmp_path / "other").symlink_to(base)
    r = drive(tmp_path, NIGHT_BASE=str(base), NIGHT_STORE=str(tmp_path / "other" / "model_a"))
    assert r.returncode == 2 and "must be apart" in r.stdout and sorted(p.name for p in base.iterdir()) == ["store.json"], r.stdout

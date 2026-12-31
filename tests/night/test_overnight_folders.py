"""NIGHT_RUNS: every overnight run has a folder of its own, a stopped one goes on in it, and the scene facts are computed once."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import SAMPLE, drive
from test_overnight_base import BIG, build, listing, pin

pytestmark = pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
SMALL = {"NIGHT_BATCH": "1", "NIGHT_CHUNK": "1"}


def runs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if re.fullmatch(r"\d{4}_\d\d_\d\d_\d{6}", p.name)) if folder.is_dir() else []


def night(run: Path) -> dict:
    return json.loads((run / "night" / "state.json").read_text(encoding="utf-8"))


def stop_after_first_chunk(run: Path) -> None:
    """The state a stopped run leaves: its last chunk was not evaluated."""
    st = night(run)
    last = sorted(st["chunks"])[-1]
    st["chunks"][last] = {**st["chunks"][last], "status": "stopped", "attempts": 1, "ingested": False}
    (run / "night" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    (run / "night" / "status.txt").write_text("2026-01-01 00:00:00 stopped: run the same command again to continue\n", encoding="utf-8")


def test_new_folder_then_goes_on_then_another_model_and_the_facts_only_once(tmp_path):
    root, said = tmp_path / "results", tmp_path / "said"
    said.mkdir()
    own = {"NIGHT_STORE": str(root), "NIGHT_RUNS": "resume", "RUN_DIR": str(said), **SMALL}
    r = drive(tmp_path, "--check", **own)
    assert r.returncode == 0 and "a new folder in" in r.stdout and not root.exists(), r.stdout + r.stderr
    r = drive(tmp_path, **own)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    [first] = runs(root)
    assert sorted(p.name for p in root.iterdir()) == [first.name, "scene_facts"]
    assert json.loads((said / "results_folder.json").read_text(encoding="utf-8")) == {"store": str(first), "base": str(root / "scene_facts")}
    assert (first / "export" / first.name / "metrics.csv").is_file() and pin(first)
    assert r.stdout.count("workbench version") == 1 and f"RECORDINGS {first.name}: 2 complete" in r.stdout, r.stdout
    facts = listing(root / "scene_facts")

    stop_after_first_chunk(first)
    r = drive(tmp_path, **{**own, "NIGHT_BATCH": "auto", "NIGHT_CHUNK": "auto"})
    assert "it keeps what it began with: batch 1, 1 recordings per evaluator run" in r.stdout, r.stdout + r.stderr
    assert r.returncode in (0, 1) and f"goes on in {first} (1 chunks done)" in r.stdout and runs(root) == [first], r.stdout + r.stderr
    assert r.stdout.count(": done in") == 1, "only the chunk that was missing is evaluated: " + r.stdout

    r = drive(tmp_path, **own)   # finished: the same again is a new run
    assert "is finished" in r.stdout and len(runs(root)) == 2, r.stdout + r.stderr
    stop_after_first_chunk(runs(root)[1])
    r = drive(tmp_path, **{**own, "NIGHT_MAX_BOXES": "100"})
    assert "has another box limit" in r.stdout and len(runs(root)) == 3, r.stdout + r.stderr
    r = drive(tmp_path, **{**own, "NIGHT_RUNS": "new"})
    assert "from the beginning" in r.stdout and len(runs(root)) == 4 and r.stdout.count(": done in") == 2, r.stdout + r.stderr
    assert listing(root / "scene_facts") == facts, "the facts are computed once and not changed by later runs"


def test_the_folder_of_the_time_before_goes_on_and_new_runs_use_its_facts(tmp_path):
    store = tmp_path / "store with space"
    r = drive(tmp_path, **SMALL)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    work = Path(str(store) + ".night")
    st = json.loads((work / "state.json").read_text(encoding="utf-8"))
    assert "asked" not in st["sig"]
    (work / "status.txt").write_text("2026-01-01 00:00:00 stopped: run the same command again to continue\n", encoding="utf-8")
    r = drive(tmp_path, NIGHT_RUNS="resume", **SMALL)
    assert "goes on with the run started before there were run folders" in r.stdout and ": done in" not in r.stdout, r.stdout + r.stderr
    assert not Path(str(store) + "_results").exists()
    r = drive(tmp_path, NIGHT_RUNS="resume", NIGHT_EVAL_RANGE="60", **SMALL)   # finished: another range is only matched again
    assert r.returncode in (0, 1) and ": done in" not in r.stdout and not Path(str(store) + "_results").exists(), r.stdout + r.stderr
    r = drive(tmp_path, NIGHT_RUNS="resume", **SMALL)
    [run] = runs(Path(str(store) + "_results"))
    assert r.returncode in (0, 1) and json.loads((run / "link.json").read_text(encoding="utf-8")) and "2 complete" in r.stdout, r.stdout + r.stderr


def test_read_only_facts_and_failed_checks_leave_nothing_behind(tmp_path):
    base, root = build(tmp_path), tmp_path / "results"
    before = listing(base)
    own = {"NIGHT_BASE": str(base), "NIGHT_STORE": str(root), "NIGHT_RUNS": "resume", **BIG}
    r = drive(tmp_path, **{**own, "NIGHT_CHECKPOINT": str(tmp_path / "gone.ckpt")})
    assert r.returncode == 2 and "CHECK FAILED" in r.stdout and not root.exists(), r.stdout + r.stderr
    r = drive(tmp_path, **own)
    [run] = runs(root)
    assert r.returncode in (0, 1) and sorted(p.name for p in root.iterdir()) == [run.name] and listing(base) == before, r.stdout + r.stderr
    r = drive(tmp_path, NIGHT_STORE=str(root), NIGHT_RUNS="resume", **BIG)   # the field with the facts is empty now
    assert r.returncode == 2 and "Sensor state, read-only" in r.stdout and runs(root) == [run], r.stdout + r.stderr


def test_a_facts_build_that_fails_keeps_the_folder_and_the_next_start_uses_it(tmp_path):
    root = tmp_path / "results"
    own = {"NIGHT_STORE": str(root), "NIGHT_RUNS": "resume", **BIG}
    r = drive(tmp_path, NIGHT_SS_PYTHON=str(tmp_path / "no_python"), **own)
    assert r.returncode in (1, 2, 3) and ": done in" not in r.stdout, r.stdout + r.stderr
    n = len(runs(root))
    r = drive(tmp_path, **own)
    assert r.returncode in (0, 1) and len(runs(root)) == max(n, 1) and "2 complete" in r.stdout, r.stdout + r.stderr

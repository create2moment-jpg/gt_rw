"""The runner of the dataset checks: it continues, says what is partial, and protects the dataset and the test split."""

from __future__ import annotations

import concurrent.futures as cf
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "dataset_checks"))
run: Any = importlib.import_module("run")


class Pool(cf.ThreadPoolExecutor):
    """Threads instead of processes: the made-up check lives only in this process."""

    def __init__(self, n: int, _ctx: Any, start: Any, args: Any) -> None:
        super().__init__(n)
        run._reader = run.open_reader(*args)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NS:
    w = NS(data=tmp_path / "data", out=tmp_path / "out", bad={"r3"}, calls=[])
    w.data.mkdir()
    rows = [NS(recording_key=f"r{i}", label_kind="auto" if i >= 8 else "manual") for i in range(10)]

    def measure(_reader: Any, key: str) -> dict[str, Any]:
        w.calls.append(key)
        if key in w.bad:
            raise OSError(f"secret path of {key}")
        return {"n": 1}

    w.check = NS(TITLE="t", VERSION=1, measure=measure, summary=lambda r: {"n": sum(x["n"] for x in r)}, lines=lambda s: ["table"], verdict=lambda s: f"n={s['n']}")
    monkeypatch.setattr(run, "open_reader", lambda _p: NS(recordings=lambda: rows))
    monkeypatch.setattr(run, "load", lambda _n: w.check)
    monkeypatch.setattr(run, "ProcessPoolExecutor", Pool)
    w.go = lambda *more: run.main(["--check", "lidar_clock", "--mode", "run", "--data", str(w.data), "--out", str(w.out), "--workers", "2", *more])
    w.report = lambda: json.loads((w.out / "lidar_clock" / "report.json").read_text())
    return w


def test_it_continues_and_tries_failed_recordings_again(world: NS) -> None:
    assert world.go() == 0
    doc = world.report()
    assert doc["failed_to_read"] == {"OSError": 1} and doc["verdict"].startswith("PARTIAL (7 of 8")
    assert "secret" not in (world.out / "lidar_clock" / "results.jsonl").read_text()
    world.bad.clear()
    world.calls.clear()
    world.go("--labels", "all")  # adds the automatic ones to what is there
    assert sorted(world.calls) == ["r3", "r8", "r9"]
    assert world.report()["verdict"] == "n=10"


def test_the_page_gets_its_report_and_the_worst_stay_here_by_name(world: NS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUN_DIR", str(tmp_path))
    world.bad.clear()
    world.check.worst = lambda r: 0.5
    assert world.go() == 0
    page = (tmp_path / "report" / "dataset_check.json").read_text()
    doc = json.loads(page)
    assert (doc["name"], doc["mode"], doc["lines"], doc["verdict"], doc["recordings_done"]) == ("lidar_clock", "run", ["table"], "n=8", 8) and "r3" not in page
    assert (world.out / "lidar_clock" / "worst.csv").read_text().splitlines()[:2] == ["recording,labels,share", "r0,manual,0.50000"]


def test_a_line_cut_off_by_a_stop_is_measured_again(world: NS) -> None:
    world.bad.clear()
    world.go()
    f = world.out / "lidar_clock" / "results.jsonl"
    f.write_bytes(f.read_bytes()[:-5])
    world.calls.clear()
    assert world.go() == 0
    assert len(world.calls) == 1 and world.report()["verdict"] == "n=8"
    world.calls.clear()
    world.go()
    assert world.calls == []


def test_results_of_another_version_are_not_mixed(world: NS, capsys: pytest.CaptureFixture[str]) -> None:
    world.go()
    world.check.VERSION = 2
    assert world.go() == 2
    assert "Choose a new result folder" in capsys.readouterr().out


def test_test_split_and_dataset_folder_are_protected(world: NS) -> None:
    assert world.go("--split", "TEST") == 2
    assert world.go("--out", str(world.data / "x")) == 2
    assert not (world.data / "x").exists() and world.calls == []


def test_a_few_are_spread_over_the_list() -> None:
    rows = [(str(i), "manual") for i in range(100)]
    assert [k for k, _ in run.choose(rows, 3)] == ["0", "49", "99"]
    assert run.choose(rows, 0) == rows


def test_a_few_means_a_few_of_each_kind_of_label() -> None:
    rows = [(f"a{i}", "auto") for i in range(100)] + [(f"m{i}", "manual") for i in range(4)]
    assert run.choose_per_kind(rows, 2) == [("m0", "manual"), ("m3", "manual"), ("a0", "auto"), ("a99", "auto")]
    assert sorted(run.choose_per_kind(rows, 0)) == sorted(rows)


def test_a_missing_dataset_version_names_the_ones_that_are_there(world: NS, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    (world.data / "train" / "dataset" / "set_train_v14").mkdir(parents=True)

    def missing(_p: Any) -> None:
        raise ValueError("no dataset folder for usage 'train', version 13")

    monkeypatch.setattr(run, "open_reader", missing)
    assert world.go("--dataset-version", "13") == 2
    text = capsys.readouterr().out
    assert "version 13" in text and "set_train_v14" in text


def settings(world: NS) -> Path:
    return world.out / "lidar_clock" / "settings.json"


def test_a_changed_rule_file_never_continues_older_results(world: NS, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    world.check.RULES_FILE = tmp_path / "rules.py"
    world.check.RULES_FILE.write_bytes(b"LIMIT = 1\n")
    world.go()
    digest = json.loads(settings(world).read_text())["rules_sha256"]
    world.check.RULES_FILE.write_bytes(b"LIMIT = 1\r\n")  # the same text checked out on Windows
    assert world.go() == 0 and run.text_digest(world.check.RULES_FILE) == digest
    world.check.RULES_FILE.write_bytes(b"LIMIT = 2\n")
    before, _ = (world.out / "lidar_clock" / "results.jsonl").read_bytes(), capsys.readouterr()
    assert world.go() == 2
    log = capsys.readouterr().out
    assert "the rule file has changed since then" in log and "Choose a new result folder" in log
    assert (world.out / "lidar_clock" / "results.jsonl").read_bytes() == before and json.loads(settings(world).read_text())["rules_sha256"] == digest
    world.out = tmp_path / "fresh"
    assert world.go() == 0


def test_a_run_from_before_the_digest_was_stored_goes_on_and_claims_nothing(world: NS, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    world.go()
    assert "rules_sha256" not in json.loads(settings(world).read_text())
    world.check.RULES_FILE = tmp_path / "rules.py"
    world.check.RULES_FILE.write_text("LIMIT = 1")
    world.bad.clear()
    world.calls.clear()
    capsys.readouterr()
    assert world.go() == 0 and world.calls == ["r3"] and "will hold results of two versions" in capsys.readouterr().out
    assert "rules_sha256" not in json.loads(settings(world).read_text())


def test_a_try_starts_afresh_after_a_rule_change(world: NS, tmp_path: Path) -> None:
    world.check.RULES_FILE = tmp_path / "rules.py"
    for text in ("LIMIT = 1", "LIMIT = 2"):
        world.check.RULES_FILE.write_text(text)
        world.calls.clear()
        assert world.go("--mode", "try") == 0 and len(world.calls) == 5


def test_the_label_check_names_its_rule_file() -> None:
    label_quality = importlib.import_module("label_quality")
    assert len(run.settings_of(label_quality, "label_quality", {})["rules_sha256"]) == 64 and Path(label_quality.RULES_FILE).name == "label_rules.py"

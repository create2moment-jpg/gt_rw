"""The command line as a user meets it: exit codes, files and texts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
from split_quality import DecisionError, read_decision
from split_quality.__main__ import main

from .made_up import RULE, SELECT, drive, record, write


@pytest.fixture
def world(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> NS:
    """300 made-up splits, a policy with a list, and the two commands."""
    w = NS(dir=tmp_path, out=tmp_path / "decision", policy=tmp_path / "policy.toml")
    w.splits, w.records = drive(300, {"jump": (0.002, 0.1), "double": (0.001, 0.001)})
    write(tmp_path / "p.jsonl", w.splits)
    write(tmp_path / "r.jsonl", w.records)
    w.policy.write_text(SELECT + RULE)

    def decide(*more: Any, records: Any = ("r.jsonl",)) -> tuple[int, str]:
        code = main(["decide", "--records", *(str(tmp_path / r) for r in records), "--population", str(tmp_path / "p.jsonl"), "--out", str(w.out), *map(str, more)])
        return code, capsys.readouterr().out

    def verify(ids: list[str]) -> tuple[int, str]:
        (tmp_path / "ids.txt").write_text("\n".join(ids))
        return main(["verify", "--decision", str(w.out), "--actual", str(tmp_path / "ids.txt")]), capsys.readouterr().out

    w.decide, w.verify = decide, verify
    w.files = lambda: sorted(p.name for p in w.out.iterdir()) if w.out.exists() else []
    return w


FILES = ["decision.json", "report.json", "report.txt", "verdicts.jsonl"]


def test_without_a_policy_it_only_reports(world: NS) -> None:
    code, log = world.decide()
    assert code == 0 and world.files() == FILES
    lines = log.splitlines()
    assert lines[0].startswith("RESULT: REPORT ONLY") and lines[-1].startswith("next: look at 30 cases each of jump.")
    with pytest.raises(DecisionError, match="only reports"):
        read_decision(world.out).selected("train")


def test_a_list_and_its_way_back(world: NS) -> None:
    code, log = world.decide("--policy", world.policy)
    assert code == 0 and world.files() == sorted([*FILES, "selection.txt"]) and "RESULT: LIST WRITTEN" in log
    d = read_decision(world.out)
    ids = (world.out / "selection.txt").read_text().split()
    assert ids == d.selected("train") and 0 < len(ids) == d.n_used < d.n_expected == 300
    assert world.verify(ids)[0] == 0


def test_the_report_has_no_split_id(world: NS) -> None:
    world.records[0] = record(world.splits[0], status="failed", why="OSError")
    write(world.dir / "r.jsonl", world.records[:-1])
    _, log = world.decide()
    for content in (log, (world.out / "report.txt").read_text(), (world.out / "report.json").read_text()):
        assert not any(s.split_id in content for s in world.splits)


def test_a_part_is_called_partial(world: NS) -> None:
    write(world.dir / "r.jsonl", world.records[:-3])
    code, log = world.decide("--policy", world.policy)
    assert code == 0 and log.startswith("RESULT: PARTIAL, 3 missing of 300 splits. LIST WRITTEN")


def test_too_small_a_part_gives_no_list(world: NS) -> None:
    write(world.dir / "r.jsonl", world.records[:200])
    code, log = world.decide("--policy", world.policy)
    assert code == 3 and world.files() == FILES and "NO LIST WRITTEN" in log and "or start the check again" in log.splitlines()[-1]


def test_shards_in_any_order_give_the_same_decision(world: NS) -> None:
    write(world.dir / "a.jsonl", world.records[:100])
    write(world.dir / "b.jsonl", world.records[100:])
    digests = set()
    for records in (["a.jsonl", "b.jsonl"], ["b.jsonl", "a.jsonl"], ["r.jsonl"]):
        assert world.decide(records=records)[0] == 0
        digests.add(read_decision(world.out).digest)
        shutil.rmtree(world.out)
    assert len(digests) == 1


def test_wrong_input_writes_nothing(world: NS) -> None:
    write(world.dir / "b.jsonl", [record(world.splits[0], 1)])
    assert world.decide(records=["r.jsonl", "b.jsonl"])[0] == 2
    assert world.decide(records=["nowhere.jsonl"])[0] == 2
    world.policy.write_text("mode")
    code, log = world.decide("--policy", world.policy)
    assert code == 2 and log.startswith("SPLIT QUALITY FAILED: policy policy.toml: ")
    assert world.files() == [] and not list(world.dir.glob(".*"))


def test_an_old_list_never_stands_beside_a_new_decision(world: NS) -> None:
    world.decide("--policy", world.policy)
    code, log = world.decide()
    assert code == 2 and "choose a new folder" in log and "selection.txt" in world.files()


def test_an_empty_folder_is_fine(world: NS) -> None:
    world.out.mkdir()
    assert world.decide()[0] == 0 and world.files() == FILES


@pytest.mark.parametrize(("name", "old", "new"), [
    ("verdicts.jsonl", '"use":false', '"use":true'), ("selection.txt", "id", "di"), ("decision.json", '"blocked": []', '"blocked": ["x"]'), ("decision.json", "max_share = 0.05", "max_share = 0.5"), ("decision.json", "{", "")])
def test_a_changed_decision_is_refused(world: NS, name: str, old: str, new: str) -> None:
    world.decide("--policy", world.policy)
    content = (world.out / name).read_text()
    assert old in content
    (world.out / name).write_text(content.replace(old, new, 1))
    with pytest.raises(DecisionError):
        read_decision(world.out)
    assert world.verify(["a"])[0] == 2


def test_a_lost_list_is_refused(world: NS) -> None:
    world.decide("--policy", world.policy)
    (world.out / "selection.txt").unlink()
    with pytest.raises(DecisionError, match="cannot read"):
        read_decision(world.out)


def test_verify_finds_missing_extra_and_double_splits(world: NS) -> None:
    world.decide("--policy", world.policy)
    ids = read_decision(world.out).selected("train")
    code, log = world.verify([*ids[2:], ids[2], "stranger"])
    doc = json.loads((world.out / "verify.json").read_text())
    assert code == 4 and log.startswith("RESULT: DIFFERENT")
    assert (doc["missing"], doc["extra"], doc["twice"], doc["decision"]) == (ids[:2], ["stranger"], [ids[2]], read_decision(world.out).digest)
    assert world.verify([])[0] == 2


def test_verify_needs_a_list(world: NS) -> None:
    world.decide()
    code, log = world.verify(["a"])
    assert code == 2 and "only reports" in log


def test_the_version_names_schemas_and_place(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    log = capsys.readouterr().out
    assert stop.value.code == 0 and "split_quality.decision/1" in log and "location: " in log


def test_a_folder_stands_for_its_record_files(world: NS) -> None:
    """Also when the list of expected splits lies in the same folder."""
    world.decide()
    one_file = read_decision(world.out).digest
    shutil.rmtree(world.out)
    (world.dir / "r.jsonl").unlink()
    write(world.dir / "b.jsonl", world.records[:100])
    write(world.dir / "a.jsonl", world.records[100:])
    assert world.decide(records=["."])[0] == 0 and read_decision(world.out).digest == one_file
    (world.dir / "empty").mkdir()
    code, log = world.decide("--out", world.dir / "second", records=["empty"])
    assert code == 2 and "no files with records" in log


@pytest.mark.parametrize("empty", [True, False])
def test_the_folder_you_are_in_is_no_result_folder(world: NS, monkeypatch: pytest.MonkeyPatch, empty: bool) -> None:
    here = world.dir / "here"
    here.mkdir()
    if not empty:
        (here / "file").touch()
    monkeypatch.chdir(here)
    code, log = world.decide("--out", ".")
    assert code == 2 and "the folder you are in" in log and len(list(here.iterdir())) == (not empty)
    assert world.decide("--out", "new")[0] == 0 and (here / "new" / "report.txt").is_file()

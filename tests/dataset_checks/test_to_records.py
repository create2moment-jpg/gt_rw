"""Results of the label check become records: the right ids and sums, and nothing that is unclear gets through. Made-up data only."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "dataset_checks")]
to_records: Any = importlib.import_module("_to_records")
run: Any = importlib.import_module("run")
sq: Any = importlib.import_module("split_quality")
RULES = importlib.import_module("label_quality").RULES
TODAY = run.text_digest(Path(importlib.import_module("label_quality").RULES_FILE))
STREAM = "label_dyo_ground_truth"


def key(i: int) -> str:
    return hashlib.sha256(f"made up {i}".encode()).hexdigest()


def row(i: int, labels: str = "auto", **more: Any) -> str:
    """One line of results.jsonl; the rule ``jump`` has 10 + i cases and i faults in two distance bands."""
    content = more or {"count": 9, "without_track": 0, "rules": {n: [[10, 0], [i, i]] if n == "jump" else [[5, 0]] for n in RULES}}
    return json.dumps({"id": run.tag(key(i)), "labels": labels, **content})


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> NS:
    """Six recordings: 0 manual, 1 to 4 automatic, 5 of another task. All measured but 5."""
    w = NS(results=tmp_path / "label_quality", out=tmp_path / "out", data=tmp_path / "data")
    w.data.mkdir()
    w.results.mkdir()
    w.settings = {"data": str(w.data), "split": "train", "label_stream": STREAM, "dataset_name": "made_up", "dataset_version": 3, "check": "label_quality", "version": 1, "rules_sha256": TODAY}
    w.rows = [NS(recording_key=key(i), label_kind=("manual", *["auto"] * 4, None)[i]) for i in range(6)]
    w.lines = [row(0, "manual"), *(row(i) for i in range(1, 5))]
    w.fields = {key(1): {"time_of_day": ["night", "dusk", "night", None], "precipitation": ["rain"], "sky": ["not used"]}}
    (w.results / "report.json").write_text('{"recordings_chosen": 6}')
    w.reader = NS(recordings=lambda: w.rows, labelled_recordings=lambda: {STREAM: [key(i) for i in range(5)]}, metadata=lambda k: NS(fields=w.fields.get(k, {})))
    monkeypatch.setattr(run, "open_reader", lambda _p: w.reader)

    def go(*more: str) -> tuple[int, str]:
        (w.results / "settings.json").write_text(json.dumps(w.settings))
        (w.results / "results.jsonl").write_text("\n".join(w.lines) + "\n")
        return to_records.main(["--results", str(w.results), "--out", str(w.out), *more]), capsys.readouterr().out

    def records() -> dict[str, Any]:
        return {r.split_id: r for r in sq.read_records([w.out / "records.jsonl"])}

    w.go, w.records = go, records
    return w


def test_ids_sums_and_groups(world: NS) -> None:
    code, log = world.go()
    got, population = world.records(), sq.read_population(world.out / "population.jsonl")
    assert code == 0 and log.startswith("RESULT: 5 of 6 splits have measurements.")
    assert set(got) == {s.split_id for s in population} == {key(i) for i in range(6)}
    assert all(got[key(i)].counts["jump"] == (10 + i, i) and set(got[key(i)].counts) == set(RULES) for i in range(5))
    assert (got[key(5)].status, got[key(0)].label_kind, got[key(5)].label_kind) == ("not_applicable", "manual", None)
    groups = {s.split_id: s.groups for s in population}
    assert groups[key(1)] == {"time_of_day": ("dusk", "night"), "precipitation": ("rain",), "road_type": ()}
    assert got[key(0)].source == sq.Source("made_up", 3, STREAM) and got[key(0)].rules_sha256 == TODAY
    assert str(world.data) not in (world.out / "records.jsonl").read_text()
    assert sq.decide(got.values(), population, sq.load_policy()).n_expected == 6


def test_a_run_from_before_the_digest_was_stored_is_used_but_never_mixed(world: NS) -> None:
    del world.settings["rules_sha256"]
    code, log = world.go()
    first, population = list(world.records().values()), sq.read_population(world.out / "population.jsonl")
    assert code == 0 and "did not record which rules" in log and "two versions" in log and first[0].rules_sha256.startswith("not recorded")
    assert sq.decide(first, population, sq.load_policy()).n_expected == 6
    world.out = world.out.with_name("second")
    world.lines[1] = row(1, failed="OSError")
    world.go()
    other = [r for r in world.records().values() if r.split_id == key(2)]
    with pytest.raises(sq.InputError, match="different versions of its rules"):
        sq.decide([*(r for r in first if r.split_id != key(2)), *other], population, sq.load_policy())


@pytest.mark.parametrize(("more", "words"), [(("--dataset-version", "4"), "dataset version 3, asked for is 4"), (("--dataset-name", "other"), "dataset made_up, asked for is other")])
def test_another_dataset_than_the_check_has_read(world: NS, more: tuple[str, str], words: str) -> None:
    code, log = world.go(*more)
    assert code == 2 and words in log and not world.out.exists()
    assert world.go("--dataset-name", "made_up", "--dataset-version", "3")[0] == 0


def test_a_selection_is_named_as_one_and_not_as_a_stopped_run(world: NS) -> None:
    report = world.results / "report.json"
    world.lines = world.lines[:1]   # --labels manual: one recording chosen and read
    report.write_text('{"recordings_chosen": 1}')
    code, log = world.go()
    assert code == 2 and "ran on a selection (1 recordings, this task has 5)" in log and "all labels and all recordings" in log and "it continues" not in log and not world.out.exists()
    report.write_text('{"recordings_chosen": 6}')   # all were asked for, four are missing: stopped
    code, log = world.go()
    assert code == 0 and "PARTIAL" in log and "it continues" in log


def test_a_later_selection_in_a_complete_folder_changes_nothing(world: NS) -> None:
    (world.results / "report.json").write_text('{"recordings_chosen": 1}')
    assert world.go()[0] == 0


@pytest.mark.parametrize(("result", "counted"), [({}, True), ({"failed": "OSError"}, True), ({"why": "no labelled frames"}, False)])
def test_a_measured_split_outside_the_label_list_is_counted_and_said(world: NS, result: dict[str, str], counted: bool) -> None:
    world.lines.append(row(5, "none", **result))
    code, log = world.go()
    got = world.records()[key(5)]
    assert code == 0 and got.status == "not_applicable" and (got.why == to_records.NOT_LISTED) is counted
    assert ("not used: 1 splits were measured, but" in log) is counted


@pytest.mark.parametrize("name", ["check", "version", "dataset_version", "label_stream"])
def test_settings_that_are_not_complete_are_an_input_error(world: NS, name: str) -> None:
    del world.settings[name]
    code, log = world.go()
    assert code == 2 and f"not complete ({name})" in log and not world.out.exists()


def test_settings_or_a_report_that_is_no_table(world: NS) -> None:
    world.settings = []
    refused(world, "not a table")


def test_a_damaged_report(world: NS) -> None:
    (world.results / "report.json").write_text("{")
    refused(world, "report.json there cannot be read")


def test_the_last_line_of_a_recording_counts(world: NS) -> None:
    world.lines = [row(1, failed="OSError"), *world.lines, row(2, failed="OSError"), row(2)]
    assert world.go()[0] == 0
    assert world.records()[key(1)].status == world.records()[key(2)].status == "ok"


def test_failed_empty_cut_off_and_missing_ones_are_told_apart(world: NS) -> None:
    world.lines = [row(0, "manual"), row(1, failed="OSError"), row(2, why="no labelled frames"), row(3)[:-20]]
    code, log = world.go()
    got = world.records()
    assert code == 0 and log.startswith("RESULT: PARTIAL, 1 of 6") and "continues" in log
    assert (got[key(1)].status, got[key(1)].why, got[key(2)].status, got[key(2)].why) == ("failed", "OSError", "not_measurable", "no labelled frames")
    assert key(3) not in got and key(4) not in got


def refused(world: NS, words: str) -> None:
    code, log = world.go()
    assert code == 2 and words in log and "Nothing was written" in log and not world.out.exists()


@pytest.mark.parametrize(("name", "value", "words"), [("dataset_version", 0, "newest"), ("dataset_name", "", "dataset name"), ("version", 2, "Run the check again"), ("check", "basic_counts", "basic_counts"), ("label_stream", "other", "unknown label stream")])
def test_unusable_settings(world: NS, name: str, value: Any, words: str) -> None:
    world.settings[name] = value
    refused(world, words)


def test_a_try_is_refused(world: NS) -> None:
    world.results = world.results.rename(world.results.with_name("label_quality_try"))
    refused(world, "mode Run")


def test_an_unfinished_check_is_refused(world: NS, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "is_file", lambda p, _f=Path.is_file: p.name != "results.jsonl" and _f(p))
    refused(world, "not finished")
    monkeypatch.undo()
    (world.results / "report.json").unlink()
    refused(world, "not finished")


def test_two_recordings_with_one_short_id(world: NS, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "tag", lambda k: k[0])
    world.rows = [NS(recording_key=c + "0" * 63, label_kind="auto") for c in "aab"]
    world.rows[1].recording_key = "a" * 64
    refused(world, "same short id")


def test_results_of_another_dataset(world: NS) -> None:
    world.lines.append(row(99))
    refused(world, "1 results belong to recordings that are not in this dataset")


def test_a_dataset_that_has_changed(world: NS) -> None:
    world.rows[1].label_kind = "manual"
    refused(world, "disagree on the kind of labels")


def test_one_drive_listed_twice(world: NS) -> None:
    world.rows.append(NS(recording_key=key(1), label_kind="auto"))
    assert world.go()[0] == 0 and len(world.records()) == 6
    world.out = world.out.with_name("second")
    world.rows.append(NS(recording_key=key(1), label_kind="manual"))
    refused(world, "twice")


def test_nothing_measured_writes_nothing(world: NS) -> None:
    world.lines = []
    refused(world, "no result for any split")


def test_the_output_stays_outside_the_dataset(world: NS) -> None:
    world.out = world.data / "x"
    refused(world, "outside the dataset")


def test_it_is_not_listed_as_a_check() -> None:
    assert not any("records" in name for name in run.checks())


def test_from_the_check_to_the_decision(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The whole way on a made-up dataset folder: the real check, the real reader, the records, the decision."""
    sys.path.append(str(ROOT / "modules" / "sensor_state_loomy" / "tests"))
    write_dataset = importlib.import_module("synthetic_dataset").write_dataset
    data, out = tmp_path / "d", tmp_path / "o"
    keys = write_dataset(data, recordings=3, frames=8)
    version = next(p.name for p in (data / "train" / "dataset").iterdir()).rsplit("_train_v", 1)
    assert run.main(["--check", "label_quality", "--mode", "run", "--labels", "all", "--data", str(data), "--out", str(out), "--workers", "1", "--dataset-name", version[0], "--dataset-version", version[1]]) == 0
    assert to_records.main(["--results", str(out / "label_quality"), "--out", str(out / "records")]) == 0
    main = importlib.import_module("split_quality.__main__").main
    assert main(["decide", "--records", str(out / "records" / "records.jsonl"), "--population", str(out / "records" / "population.jsonl"), "--out", str(out / "decision")]) == 0
    log = capsys.readouterr().out
    assert "RESULT: REPORT ONLY" in log and "3 measured" in log
    assert sorted(v.split_id for v in sq.read_decision(out / "decision").verdicts) == sorted(keys)

"""The command ``export`` (Parquet tables + metrics.csv), ``doctor --recordings`` and the ``stats_*`` queries on a store without a run."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import duckdb
import pytest
from contract_check import validate_result
from helpers import reader_of
from question_scenes import lead_boxes, make_store, run_and_match, scene, write_preds

import sensor_state
from sensor_state import app, cli
from sensor_state.metrics import selection as sel

QUERIES = Path(__file__).resolve().parents[3] / "commands" / "queries"
needs_repo = pytest.mark.skipif(not QUERIES.is_dir(), reason="commands/queries is not next to this module (a copy of the module folder alone)")


@pytest.fixture()
def facts_store(tmp_path: Path) -> str:
    return make_store(tmp_path, [scene(0), scene(1, cars=(1, 2, 4))])


@pytest.fixture()
def run_store(tmp_path: Path) -> str:
    st = make_store(tmp_path, [scene(0), scene(1, cars=(1, 2, 4))])
    folder = write_preds(tmp_path / "p", {0: [lead_boxes()] * 12, 1: [lead_boxes(cars=(1, 2))] * 12})
    run_and_match(st, folder, "A", rules=("near05m", "near1m", "strict", "far4m"))
    return st


def _one(path: Path, sql: str):
    return duckdb.connect().execute(sql.replace("FROM T", f"FROM '{path.as_posix()}'")).fetchall()


def test_export_with_a_run_writes_the_five_files_and_the_match_columns(run_store: str, tmp_path: Path):
    out = tmp_path / "out"
    res = app.export(store=run_store, out=str(out))
    assert res.exit_code == 0, res.problems
    assert sorted(p.name for p in out.iterdir()) == ["README.txt", "boxes.parquet", "frames.parquet", "metrics.csv", "objects.parquet", "recordings.parquet"]
    t = res.result["tables"]
    assert t["objects"]["file"] == "objects.parquet" and t["objects"]["rows"] > 0
    cols = {r[0] for r in duckdb.connect().execute(f"DESCRIBE SELECT * FROM '{(out / 'objects.parquet').as_posix()}'").fetchall()}
    assert {"object_key", "class", "match_result", "match_score", "match_distance_m", "match_rule", "run_name", "run_id"} <= cols
    got = dict(_one(out / "objects.parquet", "SELECT match_result, count(*) FROM T WHERE kind = 'object' GROUP BY 1"))
    assert got.get("hit", 0) > 0 and got.get("miss", 0) > 0  # scene 1 has a car the boxes do not have
    assert _one(out / "objects.parquet", "SELECT DISTINCT run_name FROM T") == [("A",)]
    assert _one(out / "boxes.parquet", "SELECT count(*) FROM T WHERE match_result = 'hit'")[0][0] > 0
    assert "evaluated" in {r[0] for r in duckdb.connect().execute(f"DESCRIBE SELECT * FROM '{(out / 'frames.parquet').as_posix()}'").fetchall()}
    assert (out / "README.txt").read_text(encoding="utf-8").count("SELECT") >= 5
    assert not list(out.glob(".writing_*"))


def test_metrics_csv_has_overall_class_and_distance_rows_and_matches_the_metrics_command(run_store: str, tmp_path: Path):
    out = tmp_path / "out"
    assert app.export(store=run_store, out=str(out)).exit_code == 0
    rows = list(csv.DictReader((out / "metrics.csv").open(encoding="utf-8")))
    names = {r["query"] for r in rows}
    assert {"my_lane", "highway"} <= names
    assert {r["by"] for r in rows} >= {"all", "class", "distance"}
    mine = next(r for r in rows if r["query"] == "my_lane" and r["by"] == "all")
    direct = app.metrics(store=run_store, names=["my_lane"]).result["answers"][0]["counts"]
    assert (int(mine["tp"]), int(mine["fn"]), int(mine["fp"])) == (direct["tp"], direct["fn"], direct["fp"])
    assert all(r["error"] == "" for r in rows)


def test_a_failing_query_is_a_row_and_a_problem_and_the_export_goes_on(run_store: str, tmp_path: Path):
    folder = tmp_path / "q"
    folder.mkdir()
    (folder / "broken.sql").write_text("-- title: broken\nno_such_column > 1\n", encoding="utf-8")
    out = tmp_path / "out"
    res = app.export(store=run_store, out=str(out), filters_dirs=[str(folder)])
    assert res.exit_code == 1 and [p.code for p in res.problems] == ["QUERY_FAILED"]
    rows = list(csv.DictReader((out / "metrics.csv").open(encoding="utf-8")))
    assert next(r["error"] for r in rows if r["query"] == "broken") != ""
    assert any(r["query"] == "my_lane" and r["error"] == "" for r in rows)
    assert (out / "objects.parquet").exists()


def test_export_without_a_run_has_facts_only_and_no_boxes(facts_store: str, tmp_path: Path):
    out = tmp_path / "out"
    res = app.export(store=facts_store, out=str(out))
    assert res.exit_code == 0, res.problems
    assert res.result["facts_only"] is True and not (out / "boxes.parquet").exists()
    cols = {r[0] for r in duckdb.connect().execute(f"DESCRIBE SELECT * FROM '{(out / 'objects.parquet').as_posix()}'").fetchall()}
    assert "class" in cols and not any(c.startswith("match_") for c in cols)
    rows = list(csv.DictReader((out / "metrics.csv").open(encoding="utf-8")))
    assert rows and all(r["tp"] == "" and r["error"] == "" for r in rows)


def test_a_second_export_replaces_the_first_and_the_default_folder_is_inside_the_store(run_store: str, capsys: pytest.CaptureFixture[str]):
    assert cli.main(["export", "--store", run_store, "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["command"] == "export" and env["result"]["out"] == "export"
    assert (Path(run_store) / "export" / "objects.parquet").exists()
    assert cli.main(["export", "--store", run_store, "--json"]) == 0
    capsys.readouterr()
    # the folder next to the store's own folders does not disturb the other commands
    assert app.validate(store=run_store).exit_code == 0
    assert app.list_contents(store=run_store).exit_code == 0
    gc = app.gc(store=run_store, dry_run=False)
    assert gc.exit_code == 0 and (Path(run_store) / "export" / "objects.parquet").exists()
    assert app.compact(store=run_store).exit_code == 0
    assert (Path(run_store) / "export" / "metrics.csv").exists()


def test_a_distance_the_run_has_not_is_a_usage_error(run_store: str, tmp_path: Path):
    assert app.export(store=run_store, out=str(tmp_path / "o"), distance=3.0).exit_code == 2


@pytest.fixture()
def wrong_class_store(tmp_path: Path) -> str:
    """One recording; the box on the second car says it is a pedestrian."""
    st = make_store(tmp_path, [scene(0)])
    boxes = lead_boxes()
    boxes[1]["class_name"] = "Pedestrian"
    run_and_match(st, write_preds(tmp_path / "p", {0: [boxes] * 12}), "A", rules=("near1m", "strict", "any_class"))
    return st


def test_any_class_gives_the_box_of_a_wrong_class_its_label(wrong_class_store: str, tmp_path: Path):
    wrong = "SELECT DISTINCT match_rule, match_result, match_distance_m IS NOT NULL, match_object_key IS NOT NULL FROM T WHERE class = 'Pedestrian'"
    plain, other = tmp_path / "plain", tmp_path / "any"
    res = app.export(store=wrong_class_store, out=str(plain))
    assert res.exit_code == 0 and res.result["any_class"] is False and res.result["rule"] == "strict"
    assert _one(plain / "boxes.parquet", wrong) == [("strict", "false", False, False)]
    assert "any class" not in (plain / "README.txt").read_text(encoding="utf-8")
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "cars.sql").write_text("-- title: cars\nclass = 'PassengerCar'\n", encoding="utf-8")
    res = app.export(store=wrong_class_store, out=str(other), any_class=True, filters_dirs=[str(tmp_path / "q")])
    assert res.exit_code == 0, res.problems
    assert validate_result(cli._envelope(res)) == [] and res.result["any_class"] is True and res.result["rule"] == "any_class"
    assert _one(other / "boxes.parquet", wrong) == [("any_class", "hit", True, True)]
    assert "rule 'any_class' (any class, match distance 2 m)" in (other / "README.txt").read_text(encoding="utf-8")
    rows = list(csv.DictReader((other / "metrics.csv").open(encoding="utf-8")))
    assert {r["by"] for r in rows} == {"all", "distance"}
    assert {r["query"]: "--any-class" in r["error"] for r in rows if r["error"]} == {"cars": True}  # said, not failed: the exit code is 0
    mine = next(r for r in rows if r["query"] == "my_lane" and r["by"] == "all")
    direct = app.metrics(store=wrong_class_store, names=["my_lane"], any_class=True).result["answers"][0]["counts"]
    assert (int(mine["tp"]), int(mine["fn"]), int(mine["fp"])) == (direct["tp"], direct["fn"], direct["fp"])
    before = next(r for r in csv.DictReader((plain / "metrics.csv").open(encoding="utf-8")) if r["query"] == "my_lane" and r["by"] == "all")
    assert int(mine["tp"]) > int(before["tp"])


def test_any_class_without_its_rule_names_the_fix(wrong_class_store: str, tmp_path: Path):
    for distance in (1.0, 4.0):
        res = app.export(store=wrong_class_store, out=str(tmp_path / "o"), any_class=True, distance=distance)
        assert res.exit_code == 2 and "any class" in res.problems[0].text and "match --run RUN --rules FILE" in res.problems[0].text and "same_class = false" in res.problems[0].text
        assert not list((tmp_path / "o").glob("*"))


def test_any_class_needs_a_run(facts_store: str, tmp_path: Path):
    res = app.export(store=facts_store, out=str(tmp_path / "o"), any_class=True)
    assert res.exit_code == 2 and "Run `match` first" in res.problems[0].text


def test_export_is_a_command(capsys: pytest.CaptureFixture[str]):
    assert "export" in sensor_state.capabilities().result["commands"]


# ---------------------------------------------------------------------------------------------------- doctor --recordings
@needs_repo
def test_doctor_lists_the_recording_keys_only_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    plain = app.doctor(reader="synthetic", data="basic")
    assert "recordings" in plain.result["data"] and "recording_keys" not in plain.result["data"]
    res = app.doctor(reader="synthetic", data="basic", recordings=True)
    keys = res.result["data"]["recording_keys"]
    assert keys == sorted(keys) and len(keys) == res.result["data"]["recordings"] > 0
    assert cli.main(["doctor", "--reader", "synthetic", "--data", "basic", "--recordings", "--json"]) in (0, 1)
    env = json.loads(capsys.readouterr().out)
    assert env["result"]["data"]["recording_keys"] == keys and not validate_result(env)
    assert reader_of(scene(0)) is not None


# -------------------------------------------------------------------------------------------------------- stats queries
def _stats() -> list[Path]:
    return sorted(QUERIES.glob("stats_*.sql"))


@needs_repo
def test_there_are_seven_stats_queries():
    assert [p.name for p in _stats()] == ["stats_confirmed_by_points.sql", "stats_label_occlusion_vs_computed.sql", "stats_objects_by_class_distance.sql",
                                          "stats_points_by_class_distance.sql", "stats_recordings_overview.sql", "stats_unknown_share.sql",
                                          "stats_visibility_by_class_distance.sql"]


@pytest.mark.parametrize("path", _stats(), ids=lambda p: p.stem)
def test_a_stats_query_runs_on_a_store_without_a_run(path: Path, facts_store: str, capsys: pytest.CaptureFixture[str]):
    res = app.metrics(store=facts_store, files=[str(path)])
    assert res.exit_code == 0, res.problems
    assert res.result["kind"] == "table" and res.result["runs"] == []
    t = res.result["table"]
    assert t["title"] and t["purpose"] and t["read"] and t["columns"]
    if path.stem != "stats_confirmed_by_points":  # needs objects that the camera cannot see
        assert t["n_rows"] > 0
    assert cli.main(["metrics", "--store", facts_store, "--file", str(path), "--json"]) == 0
    assert not validate_result(json.loads(capsys.readouterr().out))
    assert cli.main(["metrics", "--store", facts_store, "--file", str(path)]) == 0
    assert "facts only" in capsys.readouterr().out


@needs_repo
def test_a_query_on_matches_without_a_run_says_what_to_do(facts_store: str):
    res = app.metrics(store=facts_store, files=[str(QUERIES / "worst_recordings.sql")])
    assert res.exit_code == 2 and "add a run" in res.problems[0].text


@needs_repo
def test_the_stats_queries_also_run_with_a_run(run_store: str):
    for p in _stats():
        assert app.metrics(store=run_store, files=[str(p)]).exit_code == 0, p.name


@needs_repo
def test_every_file_of_the_queries_folder_parses():
    files = sel.list_files([QUERIES], shipped=False)
    assert len(files) >= len(list(QUERIES.glob("*.sql")))
    assert all(f.title for f in files if f.name.startswith("stats_"))

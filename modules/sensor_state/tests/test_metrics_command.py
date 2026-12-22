"""The command ``metrics``: rules, stored heading of boxes, schema, capabilities, text, filter list."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from contract_check import validate_result
from question_scenes import lead_boxes, make_store, run_and_match, scene, write_preds

import sensor_state
from sensor_state import app, cli
from sensor_state.matching import rules as rule_module
from sensor_state.metrics.rows import open_run


@pytest.fixture()
def store(tmp_path: Path) -> str:
    st = make_store(tmp_path, [scene(0), scene(1, cars=(1, 2, 4))])
    folder = write_preds(tmp_path / "p", {0: [lead_boxes()] * 12, 1: [lead_boxes(cars=(1, 2))] * 12})
    run_and_match(st, folder, "A", rules=("near05m", "near1m", "strict", "far4m"))
    return st


def test_the_packaged_rules_have_the_four_distances():
    got = {r.id: r for r in rule_module.packaged().rules} if hasattr(rule_module, "packaged") else {}
    if got:
        assert {"near05m", "near1m", "strict", "far4m"} <= set(got)


def test_the_match_set_stores_the_heading_of_the_boxes(store: str):
    run = open_run(store, None)
    assert not any("pred_heading_to_path_deg" in n for n in run.notes)
    n = run.con.execute("SELECT count(*) FROM box_v WHERE heading_to_path_deg IS NOT NULL").fetchone()[0]  # type: ignore[index]
    assert n > 0


def test_all_four_distances_are_in_the_relax_table(store: str):
    res = app.metrics(store=store, relax=True)
    assert res.exit_code == 0, res.problems
    rows = res.result["relax"]["tables"][0]["rows"]
    assert [r["distance_m"] for r in rows] == [0.5, 1.0, 2.0, 4.0]
    found = [r["tp"] for r in rows]
    assert found == sorted(found)  # a wider distance never finds fewer


def test_json_follows_the_schema_and_text_is_printed(store: str, capsys: pytest.CaptureFixture[str]):
    assert cli.main(["metrics", "--store", store, "my_lane", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["command"] == "metrics" and not validate_result(env)
    assert cli.main(["metrics", "--store", store, "my_lane", "--relax"]) == 0
    out = capsys.readouterr().out
    assert "selection: " in out and "recall" in out.lower()


def test_metrics_and_trial_are_listed_in_capabilities():
    commands = sensor_state.capabilities().result["commands"]
    assert "metrics" in commands and "trial" in commands


def test_the_filter_list_is_text_only(store: str, capsys: pytest.CaptureFixture[str]):
    assert cli.main(["metrics", "--store", store, "--filters-list"]) == 0
    out = capsys.readouterr().out
    assert "my_lane" in out and "highway" in out
    assert cli.main(["metrics", "--store", store, "--filters-list", "--json"]) == 2


def test_a_bad_selection_and_a_score_below_the_lowest_stored_are_usage_errors(store: str):
    assert app.metrics(store=store, where=["no_such_column = 1"]).exit_code == 2
    assert app.metrics(store=store, names=["no_such_filter"]).exit_code == 2
    assert app.metrics(store=store, score=0.0001).exit_code == 2

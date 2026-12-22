"""``metrics`` on a small real store made by the module itself (synthetic labels, synthetic runs, rules of 0.5, 1, 2 and 4 m)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from metrics_fixtures import real_store

from sensor_state.core.errors import UsageError
from sensor_state.metrics.__main__ import main
from sensor_state.metrics.engine import compute
from sensor_state.metrics.render import render_text


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory):
    return real_store(tmp_path_factory.mktemp("metrics_store"), runs=[["seed=1"], ["seed=2", "miss_rate=0.4", "score_shift=0.2"]], names=["good", "worse"])


def test_everything_selected_adds_up_and_relax_has_the_four_distances(made):
    out = compute(made["store"], runs=["good"], relax=True)
    a = out["answers"][0]
    assert a["counts"]["tp"] + a["counts"]["fn"] == a["counts"]["labels"] > 0
    rows = out["relax"]["tables"][0]["rows"]
    assert [r["distance_m"] for r in rows] == [0.5, 1.0, 2.0, 4.0] and all(r["available"] for r in rows)
    assert [r["tp"] for r in rows] == sorted(r["tp"] for r in rows)  # a wider distance never finds fewer
    assert rows[2]["tp"] == a["counts"]["tp"] and out["relax"]["hint"] == ""


def test_the_text_and_json_are_the_same_answer(made, capsys: pytest.CaptureFixture[str]):
    assert main(["--store", made["store"], "--run", "good", "--where", "distance_m < 40", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema_version"] == "1" and data["kind"] == "metrics"
    assert render_text(data).splitlines()[0].startswith("selection: distance_m < 40")
    assert main(["--store", made["store"], "--run", "good", "--where", "lane_rell = 0"]) != 0
    assert "closest: lane_rel" in capsys.readouterr().err


def test_near_plus_far_is_the_total_on_real_data(made):
    total = compute(made["store"], runs=["good"])["answers"][0]["counts"]
    near = compute(made["store"], runs=["good"], where=["distance_m < 40"])["answers"][0]["counts"]
    far = compute(made["store"], runs=["good"], where=["NOT (distance_m < 40)"])["answers"][0]["counts"]
    for k in ("tp", "fn", "fp"):
        assert near[k] + far[k] == total[k]


def test_two_runs_a_run_against_itself_and_swapped(made):
    same = compute(made["store"], runs=["good", "good"])["comparison"]
    assert all(d["difference"] in (0, 0.0) for row in same["rows"] for d in row["difference"].values() if d["difference"] is not None)
    ab = compute(made["store"], runs=["good", "worse"])["comparison"]["rows"][0]["difference"]
    ba = compute(made["store"], runs=["worse", "good"])["comparison"]["rows"][0]["difference"]
    assert ab["recall"]["difference"] < 0 and ab["recall"]["better"] == "a"
    for k in ("recall", "precision", "fp"):
        assert ab[k]["difference"] == pytest.approx(-ba[k]["difference"])


def test_by_distance_and_lists_and_a_refused_score(made):
    out = compute(made["store"], runs=["good"], by="distance", list_kind="misses", list_limit=5)
    groups = out["answers"][0]["by"]
    assert sum(g["tp"] + g["fn"] for g in groups) == out["answers"][0]["counts"]["labels"]
    assert len(out["list"]["rows"]) <= 5 and out["list"]["total"] == out["answers"][0]["counts"]["fn"]
    with pytest.raises(UsageError, match="below the lowest score"):
        compute(made["store"], runs=["good"], score=0.001)


def test_the_store_is_not_changed(made):
    before = sorted((p.name, p.stat().st_size) for p in Path(made["store"]).rglob("*") if p.is_file())
    compute(made["store"], runs=["good"], where=["true"], relax=True)
    assert before == sorted((p.name, p.stat().st_size) for p in Path(made["store"]).rglob("*") if p.is_file())


def test_every_kind_of_answer_follows_the_schema(made, tmp_path: Path):
    from sensor_state.contract import check, schema

    sch = schema("metrics")
    f = tmp_path / "t.sql"
    f.write_text("-- title: t\nSELECT recording_key, count(*) AS n FROM match_v GROUP BY 1\n", encoding="utf-8")
    results = [
        compute(made["store"], runs=["good"]),
        compute(made["store"], runs=["good"], where=["distance_m < 40"], by="class", relax=True, list_kind="misses"),
        compute(made["store"], runs=["good", "worse"], names=["near"]),
        compute(made["store"], runs=["good"], files=[f]),
        compute(made["store"], runs=["good"], where=["lidar_points > 3"]),
    ]
    for r in results:
        assert check(json.loads(json.dumps(r)), sch) == []
    assert check({"kind": "metrics"}, sch)  # the checker does complain

"""The weak spot finder: hand values, a planted weakness that must come out first and confirmed, none planted and nothing confirmed,
the hint state, two runs, and that every condition gives exactly its objects in ``metrics``."""

from __future__ import annotations

import numpy as np
import pytest
from weak_fixtures import planted_run

from sensor_state.contract import check, schema
from sensor_state.core.errors import UsageError
from sensor_state.metrics import engine
from sensor_state.metrics import weakspots as w


# ---------------------------------------------------------------------------------------------------------------- hand values
def test_expected_against_the_same_class_and_band_outside():
    # one class, two bands. Slice: 20 labels in band 0, 10 missed. Outside in band 0: 80 labels, 8 missed (rate 0.1). Band 1 untouched.
    n, m = np.array([20.0, 0.0]), np.array([10.0, 0.0])
    N, M = np.array([100.0, 50.0]), np.array([18.0, 5.0])
    exp, rate = w._expected(n, m, N, M, 10)
    assert exp == pytest.approx(2.0) and rate[0] == pytest.approx(0.1)
    assert (m.sum() - exp) == pytest.approx(8.0)  # the cost


def test_a_band_with_too_few_outside_uses_the_class_rate_outside():
    # the slice is all of band 1 (distance judged against the class): outside rate = misses of the class outside / labels outside
    n, m = np.array([0.0, 30.0]), np.array([0.0, 12.0])
    N, M = np.array([70.0, 30.0]), np.array([7.0, 12.0])
    exp, _ = w._expected(n, m, N, M, 10, by_distance=True)
    assert exp == pytest.approx(3.0)  # 30 * (7 / 70)


def test_a_slice_that_is_nearly_the_whole_class_is_neutral_where_it_cannot_be_judged():
    n, m = np.array([0.0, 30.0]), np.array([0.0, 12.0])
    N, M = np.array([70.0, 33.0]), np.array([7.0, 12.0])  # only 3 objects of the class outside, in band 1
    exp, _ = w._expected(n, m, N, M, 10, by_distance=False)
    assert exp == pytest.approx(30 * 12 / 33)  # the class rate in the band: no cost from the missing reference


def test_halves_are_balanced_stable_and_depend_on_the_key_only():
    recs = [f"r{i}" for i in range(11)]
    a = w.split_halves(recs, True, "s")
    assert sorted(set(a.tolist())) == [0, 1] and abs(int((a == 0).sum()) - int((a == 1).sum())) <= 1
    assert (a == w.split_halves(list(reversed(recs)), True, "s")[::-1]).all()
    assert (w.split_halves(recs, False, "s") == 0).all()


def test_band_edges_and_limits_come_from_a_toml_file(tmp_path):
    f = tmp_path / "b.toml"
    f.write_text("[distance_m]\nedges = [0, 15, 30]\n[limits]\nmin_labels = 50\n", encoding="utf-8")
    bands, limits = w.cfg.load(str(f))
    assert bands["distance_m"]["edges"][:3] == [0.0, 15.0, 30.0] and limits["min_labels"] == 50
    f.write_text("[nothing]\nedges = [0, 1]\n", encoding="utf-8")
    with pytest.raises(UsageError):
        w.cfg.load(str(f))


# ------------------------------------------------------------------------------------------------------------------- planted
@pytest.fixture(scope="module")
def planted():
    run = planted_run()
    return run, w.compute("x", opened=[run], top=10)


def test_the_planted_weak_spots_come_out_first_and_confirmed(planted):
    _, res = planted
    rows = res["misses"]["rows"]
    assert res["data"]["hint_only"] is False
    top = [r["title"] for r in rows[:3]]
    hidden = next(r for r in rows if r["class"] == "PassengerCar" and {f["value"] for f in r["facts"]} >= {"hidden by traffic"})
    assert rows.index(hidden) <= 1 and hidden["confirmed"] is True
    assert "20 to 40" in hidden["title"], top
    trucks = next(r for r in rows if r["class"] == "LargeVehicle" and "in a lane next to ours" in r["title"])
    assert trucks["confirmed"] is True and rows.index(trucks) <= 3
    assert hidden["recall"] < hidden["recall_similar"] - 0.3
    assert hidden["why"]["nothing"] > 0 and sum(hidden["why"].values()) == hidden["events_all"]
    assert len(hidden["examples"]) == 5 and all(e["object_key"] for e in hidden["examples"])
    assert not check(res, schema("weakspots"))


def test_false_boxes_in_our_way_at_night_come_out_first(planted):
    _, res = planted
    first = res["false"]["rows"][0]
    assert "in our way" in first["title"] and "at night" in first["title"] and first["confirmed"] is True
    assert first["per_100_frames"] > 0 and first["episodes"] > 0 and first["share_of_all_false"] > 0.3


def test_without_a_planted_weakness_nothing_is_confirmed():
    for seed in (1, 2, 3, 4):
        res = w.compute("x", opened=[planted_run(plant=False, seed=seed)], top=10)
        assert not [r for r in res["misses"]["rows"] if r["confirmed"]], (seed, [r["title"] for r in res["misses"]["rows"]])
        assert not [r for r in res["false"]["rows"] if r["confirmed"]]


def test_every_condition_gives_exactly_its_objects_in_metrics(planted):
    run, res = planted
    for r in res["misses"]["rows"][:6]:
        a = engine.compute("x", where=[r["condition"]], opened=[run])["answers"][0]["counts"]
        assert (a["labels"], a["fn"]) == (r["n"], r["events_all"]), r["title"]
    for r in res["false"]["rows"][:4]:
        a = engine.compute("x", where=[r["condition"]], opened=[run])["answers"][0]["counts"]
        assert a["fp"] == r["events_all"], r["title"]


def test_unknown_is_its_own_value_and_never_dropped():
    run = planted_run(n_rec=12)
    run.con.execute("UPDATE objects SET camera_visibility = NULL WHERE class = 'PassengerCar' AND distance_m < 30")
    nulls = run.con.execute("SELECT count(*) FROM label_v WHERE kind = 'object' AND camera_visibility IS NULL").fetchall()[0][0]
    dims = w.build_dims(run, w.cfg.BANDS, [])
    w._pairs(run, "strict", None, 0.05)
    pop, _ = w.gather_labels(run, dims, 0.05, None, [])
    d = next(i for i, x in enumerate(dims) if x.key == "visibility")
    assert nulls > 0 and int((pop.codes[d] == dims[d].n_codes - 1).sum()) == nulls
    assert pop.n == run.con.execute("SELECT count(*) FROM match WHERE object_key IS NOT NULL").fetchall()[0][0]


def test_false_boxes_use_only_facts_a_box_has():
    run = planted_run(n_rec=12)
    dims = w.build_dims(run, w.cfg.BANDS, [])
    titles = {d.title for d in dims if d.boxes}
    assert "in our way" in titles and "distance" in titles and "camera view" not in titles and "radar points" not in titles and "track age" not in titles


def test_few_recordings_give_only_a_hint():
    res = w.compute("x", opened=[planted_run(only_recordings=4)], top=5)
    assert res["data"]["hint_only"] is True
    assert any("too little data" in m["text"] for m in res["messages"])
    assert all(r["confirmed"] is None for r in res["misses"]["rows"])


def test_two_runs_show_better_worse_fixed_and_broken():
    a = planted_run(name="A")
    b = planted_run(name="B", index=1, fix_hidden=True, break_peds=True)
    res = w.compute("x", opened=[a, b], top=10)
    cm = res["compare"]["misses"]
    hidden = next(r for r in cm["rows"] if "hidden by traffic" in r["title"] and r["class"] == "PassengerCar" if "class" in r) if False else \
        next(r for r in cm["rows"] if r["title"].startswith("Cars") and "hidden by traffic" in r["title"])
    assert hidden["verdict"] == "better" and hidden["change"] < 0 and hidden["interval"][1] < 0
    peds = next(r for r in cm["rows"] if r["title"].startswith("Pedestrians"))
    assert peds["verdict"] == "worse" and peds["change"] > 0
    miss_a = {r[0] for r in a.con.execute("SELECT object_key FROM match WHERE object_key IS NOT NULL AND prediction_key IS NULL").fetchall()}
    miss_b = {r[0] for r in b.con.execute("SELECT object_key FROM match WHERE object_key IS NOT NULL AND prediction_key IS NULL").fetchall()}
    fb = cm["fixed_broken"]
    assert fb["fixed"]["total"] == len(miss_a - miss_b) and fb["broken"]["total"] == len(miss_b - miss_a)
    assert fb["fixed"]["by_class"]["PassengerCar"] > 0 and fb["broken"]["by_class"] == {"Pedestrian": fb["broken"]["total"]}
    assert not check(res, schema("weakspots"))


def test_settings_errors_are_usage_errors():
    run = planted_run(n_rec=12)
    with pytest.raises(UsageError):
        w.compute("x", opened=[run], kind="nothing")
    with pytest.raises(UsageError):
        w.compute("x", opened=[run], top=0)


def test_command_json_text_and_capabilities(tmp_path, capsys):
    import json

    from contract_check import validate_result
    from metrics_fixtures import real_store

    import sensor_state
    from sensor_state import cli

    st = real_store(tmp_path, recs=3)["store"]
    assert cli.main(["weakspots", "--store", st, "--min-labels", "5", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["command"] == "weakspots" and not validate_result(env)
    assert env["result"]["data"]["hint_only"] is True
    assert cli.main(["weakspots", "--store", st, "--min-labels", "5", "--kind", "misses"]) == 0
    assert "weak spots of" in capsys.readouterr().out
    assert "weakspots" in sensor_state.capabilities().result["commands"]


def test_a_row_carries_its_two_largest_causes_of_why(planted):
    """The finer split (why_config.CAUSES): at most two per row, the largest first, counts of the same events as the coarse "why"."""
    from sensor_state.metrics import why_config as wcfg

    _, res = planted
    for kind in ("misses", "false"):
        for r in res[kind]["rows"]:
            c = r["causes"]
            assert 1 <= len(c) <= 2 and c == sorted(c, key=lambda x: -x["n"])
            assert all(x["id"] in wcfg.BY_ID and wcfg.BY_ID[x["id"]].kind == kind and x["area"] == wcfg.BY_ID[x["id"]].area for x in c)
            assert sum(x["n"] for x in c) <= (r["events_all"])
    hidden = next(r for r in res["misses"]["rows"] if r["class"] == "PassengerCar" and "20 to 40" in r["title"])
    assert all(e["cause"] in wcfg.MISS_IDS for e in hidden["examples"])


def test_a_failure_of_the_causes_never_loses_the_weak_spots(monkeypatch):
    from sensor_state.metrics import why_causes as wc

    def boom(*a, **k):
        raise RuntimeError("no causes today")

    monkeypatch.setattr(wc, "causes_for", boom)
    res = w.compute("x", opened=[planted_run()], top=5)
    assert res["misses"]["rows"] and all(r["causes"] == [] for r in res["misses"]["rows"])
    assert any("finer causes" in m["text"] for m in res["messages"])

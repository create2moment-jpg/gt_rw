"""``--sensor-set`` in the commands (DR-36): the run's own set, one set for two runs, old stores, and no write."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import duckdb
import pytest
from contract_check import validate_result
from helpers import NS, all_specs, reader_of, tree
from metrics_fixtures import RULES_TOML

import sensor_state
from sensor_state import app, cli
from sensor_state.metrics import engine, weakspots, why
from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    box,
    camera_at,
    ego_at,
    lidar_points,
    radar_points,
)

QUERIES = Path(__file__).resolve().parents[3] / "commands" / "queries"
PARTS = ("object_camera_part", "object_radar_point", "recording_sensors", "frame_camera", "frame_radar")


def scene(i: int) -> SceneRecording:
    """Ten frames: car 1 ahead (both cameras), car 2 ahead behind a bus, car 3 behind us (only the rear camera), each with a radar point."""
    frames = []
    for f in range(10):
        labels = [box(1, (15.0, 4.0, 0.75)), box(2, (40.0, 0.0, 0.75)), box(4, (20.0, 0.0, 1.5), (8.0, 4.0, 4.0)), box(3, (-20.0, 0.0, 0.75))]
        pts = [(x, y, -0.02, 5.0, 20.0, r, 0.0) for x, y, r in ((15.0, 4.0, 1), (15.0, 4.0, 2), (40.0, 0.0, 1), (-20.0, 0.0, 3))]
        frames.append(SceneFrame(NS + f * NS // 2, labels, ego_at(5.0 * f, 0.0, 0.0, 10.0), radar_points(pts), lidar_points([(-20.0, 0.0, 0.75)] * 6)))
    return SceneRecording(key=f"{i + 1:064x}", frames=frames, cameras={"fc1": camera_at((1.0, 0.0, 1.4)), "rear": camera_at((-1.0, 0.0, 1.4), yaw_deg=180.0)})


def build_facts(store: str, *, old: bool = False, cameras: tuple[str, ...] = (), shift: float = 0.0) -> str:
    names = [n for n, s in all_specs().items() if not s.spine and not (old and n in PARTS)]
    scenes = [scene(i) for i in range(3)]
    if shift:
        scenes[0].frames[0].labels[0] = box(1, (15.0 + shift, 4.0, 0.75))
    res = sensor_state.build(out=store, reader=reader_of(*scenes), overrides=[f"build.facts={json.dumps(names)}", f"facts.object_camera.cameras={json.dumps(cameras)}"])
    assert res.exit_code == 0, res.problems
    return res.result["dataset_version"]


def make(root: Path, *, old: bool = False, cameras: tuple[str, ...] = ()) -> dict[str, str]:
    """A store with run A (config name says 1v5r) and run B (no rule fits: every sensor). ``old``: without the tables per sensor."""
    store = str(root / "store")
    build_facts(store, old=old, cameras=cameras)
    rules = root / "rules.toml"
    rules.write_text(RULES_TOML, encoding="utf-8")
    out = {"store": store}
    for name, config, seed in (("A", "t2_1v5r_base", "1"), ("B", "something", "2")):
        r = app.add_run(store=store, reader="synthetic", data=store, reader_options=[f"seed={seed}", "miss_rate=0.5"], run_name=name, config_name=config)
        assert r.exit_code == 0, r.problems
        m = app.match(store=store, run=r.result["run_id"], rules_file=str(rules))
        assert m.exit_code == 0, m.problems
        out[name], out[f"ms_{name}"] = r.result["run_id"], m.result["match_set_id"]
    return out


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    return make(tmp_path_factory.mktemp("sets"))


@pytest.fixture(scope="module")
def old(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    return make(tmp_path_factory.mktemp("old_sets"), old=True)


def labels(res) -> int:
    return res["answers"][0]["counts"]["labels"]


def ask(made, condition="camera_visibility = 'outside_view'", runs=("A",), **kw):
    return engine.compute(made["store"], runs=list(runs), where=[condition], **kw)


def test_a_run_is_answered_with_its_own_set(made):
    a, b = ask(made), ask(made, runs=("B",))
    assert (a["sensor_set"]["name"], a["sensor_set"]["source"], a["sensor_set"]["cameras"], a["sensor_set"]["lidar"]) == ("1v5r", "config_name", ["fc1"], False)
    assert (b["sensor_set"]["name"], b["sensor_set"]["source"]) == ("all", "default") and any("sets assign" in n for n in b["sensor_set"]["notes"])
    assert labels(a) == 30 and labels(b) == 0  # car 3 is behind us: only the rear camera has it
    assert labels(ask(made, sensor_set="own")) == 30 and labels(ask(made, sensor_set="all")) == 0
    assert ask(made, sensor_set="all")["sensor_set"]["source"] == "asked"


def test_a_query_file_of_the_repository_gives_other_numbers_under_another_set(made):
    if not QUERIES.is_dir():
        pytest.skip("commands/queries not found (module used outside the repository)")
    def of(s, name):
        return engine.compute(made["store"], runs=["A"], names=[name], filters_dirs=[str(QUERIES)], sensor_set=s)
    assert (labels(of("1v5r", "outside_camera_but_radar")), labels(of("all", "outside_camera_but_radar"))) == (30, 0)
    assert labels(of("1v5r", "hidden_by_traffic")) == labels(of("all", "hidden_by_traffic")) == 30  # car 2 behind the bus
    def table(s):
        t = of(s, "stats_visibility_by_class_distance")["table"]  # a complete SELECT with a star
        return [r[t["columns"].index("outside_view_share")] for r in t["rows"]]
    assert sum(table("1v5r")) > 0 == sum(table("all"))
    lidar = {s: next(r[4] for r in of(s, "stats_unknown_share")["table"]["rows"] if r[1] == "lidar_points") for s in ("1v5r", "all")}
    assert lidar == {"1v5r": 1.0, "all": 0.0}


def test_two_runs_have_the_same_objects_and_the_answer_says_which_set_chose_them(made):
    ab, ba = ask(made, runs=("A", "B")), ask(made, runs=("B", "A"))
    assert [x["counts"]["labels"] for x in ab["answers"]] == [30, 30] and [x["counts"]["labels"] for x in ba["answers"]] == [0, 0]
    s = ab["sensor_set"]
    assert s["name"] == "1v5r" and s["selection"]["chosen_by"] == "first_run" and s["selection"]["same"] is False
    assert [(r["run_name"], r["name"]) for r in s["selection"]["runs"]] == [("A", "1v5r"), ("B", "all")] and "run B uses set 'all'" in s["selection"]["text"]
    asked = ask(made, runs=("B", "A"), sensor_set="1v5r")["sensor_set"]
    assert asked["name"] == "1v5r" and asked["selection"]["chosen_by"] == "asked"
    assert ask(made, runs=("B", "B"))["sensor_set"]["selection"]["same"] is True


def test_the_order_of_three_runs_changes_no_value_with_equal_limits_and_a_named_set(made):
    def of(order, **kw):
        res = app.metrics(store=made["store"], runs=list(order), score=0.3, **kw)
        assert res.exit_code == 0 and validate_result(cli._envelope(res)) == []
        return res.result
    for where in ([], ["camera_visibility = 'outside_view'"]):
        got = [of(o, where=where, sensor_set="1v5r") for o in ("ABB", "BAB", "BBA")]
        by_name = [{n: {k: v for k, v in m.items() if k != "run"} for n, m in zip(o, r["many"][0]["models"], strict=True)} for o, r in zip(("ABB", "BAB", "BBA"), got, strict=True)]
        assert by_name[0] == by_name[1] == by_name[2] and by_name[0]["A"] != by_name[0]["B"] and got[0]["many"][0]["ground"] == got[2]["many"][0]["ground"]
        assert all(r["first_decides"] == {"run": 0, "sensor_set": None} for r in got)  # the set was asked for
    own = of("ABB")
    assert own["first_decides"]["sensor_set"] == "1v5r" and "the objects of all 3 runs are chosen with set '1v5r'" in own["sensor_set"]["selection"]["text"]
    assert "run C uses set 'all'" in own["sensor_set"]["selection"]["text"]


def causes(answer) -> set[str]:
    return {c["id"] for c in answer["misses"]["causes"]}


def test_why_explains_each_run_with_its_own_set(made):
    """Car 3 stands behind us with one radar point: too few. Its misses are outside the camera for A, and in view of the rear camera for B."""
    both = why.compute(made["store"], runs=["A", "B"], where=["x_m < 0"], kind="misses")
    a, b = both["answers"]
    assert a["misses"]["total"] > 0 and b["misses"]["total"] > 0
    assert "outside_camera" in causes(a) and "outside_camera" not in causes(b) and causes(b) & {"never_found_camera", "lost_in_view"}
    chosen = why.compute(made["store"], runs=["A", "B"], where=["camera_visibility = 'outside_view'"], kind="misses")
    assert [x["misses"]["total"] for x in chosen["answers"]] == [x["misses"]["total"] for x in both["answers"]]  # the same objects by A's set
    assert causes(chosen["answers"][1]) == causes(b) and "new model run" in chosen["border"]
    one = why.compute(made["store"], runs=["A"], where=["x_m < 0"], kind="misses", sensor_set="all")
    assert "outside_camera" not in causes(one["answers"][0]) and one["sensor_set"]["name"] == "all"


def test_why_keeps_the_lidar_as_the_reference_for_the_label_when_the_set_has_none(made):
    res = why.compute(made["store"], runs=["A"], where=["x_m < 0"], kind="misses", list_id="misses")
    assert res["sensor_set"]["lidar"] is False and "label_doubtful" not in causes(res["answers"][0])  # six lidar points in the box


def test_weak_spots_of_one_and_two_runs(made):
    one = weakspots.compute(made["store"], runs=["A"], min_labels=5, min_recordings=1)
    assert one["sensor_set"]["name"] == "1v5r"
    two = weakspots.compute(made["store"], runs=["A", "B"], min_labels=5, min_recordings=1)
    assert two["sensor_set"]["selection"]["same"] is False and two["compare"]["misses"] is not None
    assert not any(m["level"] == "warning" and "finer causes" in m["text"] for m in (*one["messages"], *two["messages"]))


def test_ask_uses_the_set_and_its_answer_id_knows_it(made):
    of = lambda **kw: app.ask(store=made["store"], question="q3", **kw).result  # noqa: E731
    own = of(match_sets=[made["ms_A"]])
    assert own["sensor_set"]["name"] == "1v5r" and own["answer_id"] != of(match_sets=[made["ms_A"]], sensor_set="all")["answer_id"]
    assert of(match_sets=[made["ms_A"], made["ms_B"]])["sensor_set"]["selection"]["chosen_by"] == "first_run"


def test_an_old_store_answers_as_built_and_refuses_a_set(old):
    a = ask(old)
    assert (a["sensor_set"]["name"], a["sensor_set"]["fingerprint"], a["sensor_set"]["source"]) == ("as built", None, "as_built") and labels(a) == 0
    assert any("no tables per sensor" in n for n in a["sensor_set"]["notes"])
    res = app.metrics(store=old["store"], sensor_set="1v5r")
    assert res.exit_code == 2 and res.problems[0].code == "SET_STORE_OLD" and res.result == {}
    assert "this store holds totals for cameras all only; run Build scene facts again (it adds the missing tables), or ask with 'as built'" in res.problems[0].text
    assert labels(ask(old, sensor_set="as built")) == 0
    out = why.compute(old["store"], runs=["A"], kind="misses")
    assert any("camera facts are as built" in m["text"] for m in out["messages"])  # A reads fc1 only, the totals count both cameras
    assert not any("camera facts" in m["text"] for m in why.compute(old["store"], runs=["B"], kind="misses")["messages"])


def test_after_building_again_a_run_of_the_old_version_uses_the_new_tables_without_matching(tmp_path):
    made = make(tmp_path, old=True)
    assert labels(ask(made)) == 0
    new = build_facts(made["store"])
    before = tree(Path(made["store"]))
    res = ask(made)
    assert (res["sensor_set"]["name"], res["sensor_set"]["source"]) == ("1v5r", "config_name") and labels(res) == 30
    assert res["runs"][0]["dataset_version"] != new and not any("Build scene facts" in n for n in res["sensor_set"]["notes"])
    assert labels(ask(made, sensor_set="1v5r", runs=("A", "B"))) == 30
    v = app.views(store=made["store"], version=res["runs"][0]["dataset_version"], sensor_set="1v5r")
    assert v.exit_code == 0 and "sensor_lines" in v.result["statements"] and tree(Path(made["store"])) == before


def test_changed_labels_need_matching_again_and_the_text_says_so(tmp_path):
    made = make(tmp_path, old=True)
    build_facts(made["store"], shift=0.5)
    note = " ".join(ask(made)["sensor_set"]["notes"])
    assert "match this model again" in note and f"match --store <store> --run {made['A']}" in note and "run Build scene facts" not in note
    res = app.metrics(store=made["store"], runs=["A"], sensor_set="1v5r")
    assert res.problems[0].code == "SET_STORE_OLD" and "match this model again" in res.problems[0].text and "Build scene facts" not in res.problems[0].text
    assert app.match(store=made["store"], run=made["A"], rules_file=str(tmp_path / "rules.toml")).exit_code == 0
    assert labels(ask(made)) == 30
    mixed = app.metrics(store=made["store"], runs=["A", "B"])
    assert mixed.exit_code == 2 and "must be matched again" in mixed.problems[0].text


def test_old_totals_of_the_front_camera_do_not_say_unseen_for_a_model_with_more_cameras(tmp_path):
    made = make(tmp_path, old=True, cameras=("fc1",))
    b = why.compute(made["store"], runs=["B"], where=["x_m < 0"], kind="misses")
    assert not causes(b["answers"][0]) & {"outside_camera", "hidden_from_camera", "lost_hidden"}
    assert sum("may be in view of another one" in m["text"] for m in b["messages"]) == 1
    ahead = causes(why.compute(made["store"], runs=["B"], where=["x_m BETWEEN 0 AND 16"], kind="misses")["answers"][0])
    assert ahead & {"never_found_camera", "lost_in_view"}  # "seen" stays known
    a = why.compute(made["store"], runs=["A"], where=["x_m < 0"], kind="misses")
    assert "camera facts" not in " ".join(m["text"] for m in a["messages"]) and "outside_camera" in causes(a["answers"][0])  # the totals are those of A


def test_a_radar_the_set_leaves_out_still_shows_that_the_label_is_right(made):
    """Car 1 has points of radars 1 and 2 and no lidar point: with a set of radar 3 its label is not doubtful."""
    (Path(made["store"]) / "sets").mkdir(exist_ok=True)
    f = Path(made["store"]) / "sets" / "r3.toml"
    f.write_text('[sensor_set]\ncameras = ["fc1"]\nradars = [3]\nlidar = false\n', encoding="utf-8")
    try:
        got = {s: causes(why.compute(made["store"], runs=["A"], where=["y_m > 3"], kind="misses", sensor_set=s)["answers"][0]) for s in ("1v5r", "r3")}
    finally:
        f.unlink()
    assert got["1v5r"] and "label_doubtful" not in got["1v5r"] | got["r3"]


def test_an_unknown_set_is_an_error_with_a_code_in_every_command(made):
    s = made["store"]
    for res in (app.metrics(store=s, sensor_set="nope"), app.why(store=s, sensor_set="nope"), app.weakspots(store=s, sensor_set="nope"),
                app.ask(store=s, question="q3", sensor_set="nope"), app.export(store=s, sensor_set="nope"), app.views(store=s, sensor_set="nope")):
        assert res.exit_code == 2 and res.problems[0].code == "SET_UNKNOWN" and "1v5r" in res.problems[0].text


def test_answers_never_write_and_follow_the_contract(made, tmp_path, capsys):
    before = tree(Path(made["store"]))
    s = made["store"]
    for args in (["metrics", "--where", "camera_visibility = 'visible'"], ["metrics", "--run", "A", "--run", "B"], ["why", "--run", "A"], ["weakspots", "--run", "A"],
                 ["ask", "--question", "q3"], ["views", "--run", "A"], ["export", "--out", str(tmp_path / "x"), "--run", "A"]):
        for value in ("own", "1v5r", "as-built"):
            code = cli.main([args[0], "--store", s, "--sensor-set", value, *args[1:], "--json"])
            env = json.loads(capsys.readouterr().out)
            assert code == 0, env["problems"]
            assert validate_result(env) == []
            assert env["result"]["sensor_set"]["name"] == {"own": env["result"]["sensor_set"]["name"], "1v5r": "1v5r", "as-built": "as built"}[value]
    assert tree(Path(s)) == before
    for args in (["metrics"], ["why"], ["weakspots"], ["ask", "--question", "q3"]):  # the text for people names the set
        assert cli.main([args[0], "--store", s, *args[1:]]) == 0 and "sensor set: " in capsys.readouterr().out


def test_the_export_has_the_values_and_the_name_of_the_set(made, tmp_path):
    res = app.export(store=made["store"], out=str(tmp_path / "x"), run="A", filters_dirs=[str(QUERIES)] if QUERIES.is_dir() else [])
    assert res.exit_code == 0, res.problems
    got = duckdb.connect().execute(f"SELECT DISTINCT sensor_set, best_camera, lidar_points FROM '{(tmp_path / 'x' / 'objects.parquet').as_posix()}' ORDER BY ALL").fetchall()
    assert got == [("1v5r", "fc1", None), ("1v5r", None, None)]
    with (tmp_path / "x" / "metrics.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["sensor_set"] for r in rows} == {"1v5r"} and not [r for r in rows if r["error"]]
    if QUERIES.is_dir():
        assert next(r["labels"] for r in rows if r["query"] == "outside_camera_but_radar" and r["by"] == "all") == "30"

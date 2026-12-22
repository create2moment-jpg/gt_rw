"""Sensor sets (SENSOR_SETS.md, step 2): loader, names, resolve order, assignment, and that asking never writes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import GuardedHandler, reader_of, register_guarded, tree

import sensor_state
from sensor_state import app, cli
from sensor_state.contract import check, schema
from sensor_state.core.errors import UsageError
from sensor_state.facts.object_visibility import Params
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points
from sensor_state.sets import (
    SetError,
    Thresholds,
    UnknownSet,
    assign,
    check_name,
    list_sets,
    load_set,
    new_set,
    packaged_names,
    parse_set,
    resolve,
)
from sensor_state.store import FsStore, catalog_entries, open_existing

GOOD = """
[sensor_set]
cameras = ["fc1", "bc1"]
radars = [3, 1]
lidar = false
camera_range_m = 60
radar_max_age_ms = 250.5
[sensor_set.thresholds]
partly_share = 0.3
min_radar_points = 4
"""
H1 = "a" * 64


def _scene() -> SceneRecording:
    frames = [SceneFrame(i * 500_000_000, [box(1, (20.0, 0.0, 0.75))], ego_at(), radar_points([]), lidar_points([])) for i in range(2)]
    return SceneRecording(key=H1, frames=frames)


def _store(tmp_path: Path, *configs: str | None) -> tuple[str, list[str]]:
    store = str(tmp_path / "store")
    assert sensor_state.build(out=store, reader=reader_of(_scene())).exit_code == 0
    ids = []
    for c in configs:
        res = app.add_run(store=store, reader="synthetic", data=store, config_name=c)
        assert res.exit_code == 0, res.problems
        ids.append(res.result["run_id"])
    return store, ids


# -- loader ---------------------------------------------------------------------------------------------------
def test_packaged_sets_load_and_the_defaults_equal_the_visibility_parameters():
    assert packaged_names() == ["1v5r", "all", "gt_offline"]
    p = Params()
    t = Thresholds()
    assert (t.outside_view_share, t.hidden_traffic_share, t.partly_share, t.min_lidar_points, t.min_radar_points) == (
        p.outside_view_share, p.hidden_traffic_share, p.partly_share, p.min_lidar_points, p.min_radar_points)
    one = load_set("1v5r").set
    assert (one.cameras, one.radars, one.lidar, one.camera_range_m, one.radar_max_age_ms) == (("fc1",), "all", False, None, None)
    assert load_set("all").set.cameras == "all" and load_set("all").origin == "packaged"


def test_a_good_file_is_read_sorted_and_round_trips():
    s = parse_set(GOOD, "mine")
    assert s.cameras == ("bc1", "fc1") and s.radars == (1, 3) and s.lidar is False
    assert s.camera_range_m == 60.0 and s.radar_max_age_ms == 250.5
    assert s.thresholds == Thresholds(partly_share=0.3, min_radar_points=4)
    assert parse_set(s.to_toml(), "mine") == s
    for n in packaged_names():
        packed = load_set(n).set
        assert parse_set(packed.to_toml(), n) == packed


@pytest.mark.parametrize("text,match", [
    ("", "is empty"),
    ("[sensor_set", "not valid TOML"),
    ("[other]\nx = 1\n", "unknown key 'other'"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = true\nlidr = 1\n', "unknown key 'lidr'"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\n', "missing key 'lidar'"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = "yes"\n', "lidar must be true or false"),
    ('[sensor_set]\ncameras = []\nradars = "all"\nlidar = true\n', "non-empty list"),
    ('[sensor_set]\ncameras = "fc1"\nradars = "all"\nlidar = true\n', "not the text 'fc1'"),
    ('[sensor_set]\ncameras = ["fc1", "fc1"]\nradars = "all"\nlidar = true\n', "twice"),
    ('[sensor_set]\ncameras = [1]\nradars = "all"\nlidar = true\n', "every name must be text"),
    ('[sensor_set]\ncameras = "all"\nradars = []\nlidar = true\n', "non-empty list of radar ids"),
    ('[sensor_set]\ncameras = "all"\nradars = [1.5]\nlidar = true\n', "whole number"),
    ('[sensor_set]\ncameras = "all"\nradars = [true]\nlidar = true\n', "whole number"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = true\ncamera_range_m = 0\n', "above 0"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = true\nradar_max_age_ms = "x"\n', "radar_max_age_ms must be a number"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = true\n[sensor_set.thresholds]\npartly_share = 1.5\n', "from 0 to 1"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = true\n[sensor_set.thresholds]\nmin_lidar_points = 2.5\n', "whole number"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = true\n[sensor_set.thresholds]\nnear_m = 1\n', "unknown key 'near_m'"),
    ('[sensor_set]\ncameras = "all"\nradars = "all"\nlidar = true\ndescription = 5\n', "description"),
])
def test_the_loader_refuses_with_a_clear_text(text, match):
    with pytest.raises(SetError, match=match):
        parse_set(text, "x")


def test_the_fingerprint_follows_the_values_only():
    a = parse_set(GOOD, "one")
    b = parse_set(GOOD.replace('["fc1", "bc1"]', '["bc1", "fc1"]').replace("[3, 1]", "[1, 3]"), "two")
    assert a.fingerprint == b.fingerprint and len(a.fingerprint) == 32
    assert parse_set(GOOD.replace("250.5", "251"), "one").fingerprint != a.fingerprint
    assert load_set("1v5r").set.fingerprint != load_set("all").set.fingerprint


# -- names ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["", "../x", "a/b", "a\\b", "A", "x y", "x.toml", ".x", "-x", "nul", "com1", "a" * 41, "ä", "as_built", None, 5])
def test_unsafe_names_are_refused(bad):
    with pytest.raises(SetError):
        check_name(bad)
    with pytest.raises(UsageError):
        load_set(bad)  # type: ignore[arg-type]


def test_names_that_are_fine():
    for n in ("1v5r", "gt_offline", "my-set_2", "a"):
        assert check_name(n) == n


# -- store sets, new -------------------------------------------------------------------------------------------
def test_new_copies_a_set_into_the_store_and_never_overwrites(tmp_path):
    store, _ = _store(tmp_path, None)
    loc = open_existing(store)
    made = new_set(loc, "1v5r", "front_only")
    assert made.origin == "store" and (Path(store) / "sets" / "front_only.toml").is_file()
    assert load_set("front_only", loc).set.fingerprint == load_set("1v5r").set.fingerprint
    for name in ("front_only", "all"):
        with pytest.raises(SetError, match="exists already"):
            new_set(loc, "all", name)
    with pytest.raises(UnknownSet):
        new_set(loc, "nope", "other")
    with pytest.raises(SetError):
        new_set(loc, "all", "../outside")
    assert not (Path(store).parent / "outside.toml").exists()
    with pytest.raises(UnknownSet):
        load_set("front_only")  # a store set is not visible without its store


def test_list_reports_unusable_store_files_and_reserved_names(tmp_path):
    store, _ = _store(tmp_path, None)
    sets_dir = Path(store) / "sets"
    sets_dir.mkdir()
    (sets_dir / "broken.toml").write_text("[sensor_set]\nlidar = 3\n", encoding="utf-8")
    (sets_dir / "all.toml").write_text("[sensor_set]\ncameras = ['x']\nradars = 'all'\nlidar = true\n", encoding="utf-8")
    (sets_dir / "Bad Name.toml").write_text("x", encoding="utf-8")
    good, bad = list_sets(open_existing(store))
    assert [s.set.name for s in good] == ["1v5r", "all", "gt_offline"]
    assert {b["name"] for b in bad} == {"broken", "all"}
    assert load_set("all", open_existing(store)).set.cameras == "all"  # the packaged one wins


# -- resolve ----------------------------------------------------------------------------------------------------
def test_resolve_order_assigned_then_config_name_then_default(tmp_path):
    store, (a, b, c, d) = _store(tmp_path, "model_1v5r_v3", "ground_truth_x", "something_else", None)
    loc = open_existing(store)
    r = resolve(loc, a)
    assert (r.set.name, r.source, r.notes, r.config_name) == ("1v5r", "config_name", (), "model_1v5r_v3")
    assert resolve(loc, b).set.name == "gt_offline"
    for run, why in ((c, "in no rule"), (d, "no config name")):
        r = resolve(loc, run)
        assert (r.set.name, r.source) == ("all", "default") and why in r.notes[0] and "assign" in r.notes[0]
    assign(loc, a, "gt_offline")
    r = resolve(loc, a)
    assert (r.set.name, r.source) == ("gt_offline", "assigned")
    assert resolve(loc, a[:8]).run_id == a
    assert resolve(loc, None).run_id == d  # the newest run


def test_a_config_name_that_fits_two_sets_is_not_guessed(tmp_path):
    store, (a,) = _store(tmp_path, "1v5r_ground_truth")
    r = resolve(open_existing(store), a)
    assert r.set.name == "all" and "more than one set" in r.notes[0]


def test_assign_twice_latest_wins_and_the_run_does_not_change(tmp_path):
    store, (a, b) = _store(tmp_path, "m1", "m2")
    loc = open_existing(store)
    before = tree(Path(store))
    runs_before = {k: v for k, v in before.items() if "/runs/" in f"/{k}" or k.startswith("store/runs/")}
    ids_before = catalog_entries(loc, "run")
    assign(loc, a, "1v5r")
    assign(loc, a, "gt_offline")
    assign(loc, b, "1v5r")
    assert resolve(loc, a).set.name == "gt_offline" and resolve(loc, b).set.name == "1v5r"
    after = tree(Path(store))
    new = sorted(set(after) - set(before))
    assert len(new) == 3 and all("/catalog/" in f"/{k}" and "-setassign-" in k for k in new)
    assert {k: v for k, v in after.items() if k in before} == before  # nothing that was there is rewritten
    assert {k: v for k, v in after.items() if "runs/" in k} == runs_before  # run manifests: same bytes
    assert catalog_entries(loc, "run") == ids_before
    entries = [json.loads(after[k]) for k in new]
    assert {e["run_id"] for e in entries} == {a, b} and all(e["set_fingerprint"] for e in entries)
    again = resolve(open_existing(store), a)  # a fresh reader sees the same
    assert again.set.name == "gt_offline"
    # other kinds are not disturbed by the new kind
    assert [e["id"] for e in catalog_entries(loc, "run")] == [a, b]
    assert sensor_state.validate(store=store).exit_code == 0


def test_assign_refuses_an_unknown_set_or_run_and_writes_nothing(tmp_path):
    store, (a, _b) = _store(tmp_path, "m1", "m2")
    loc = open_existing(store)
    before = tree(Path(store))
    with pytest.raises(UnknownSet):
        assign(loc, a, "nope")
    with pytest.raises(UsageError, match="no run"):
        assign(loc, "zzzz", "all")
    with pytest.raises(UsageError):
        assign(loc, "", "all")  # the start of every id is not a choice
    assert tree(Path(store)) == before


def test_an_assigned_set_that_changed_is_noted_and_one_that_vanished_is_an_error(tmp_path):
    store, (a,) = _store(tmp_path, "m1")
    loc = open_existing(store)
    new_set(loc, "all", "mine")
    assign(loc, a, "mine")
    path = Path(store) / "sets" / "mine.toml"
    path.write_text(path.read_text(encoding="utf-8").replace("lidar = true", "lidar = false"), encoding="utf-8")
    r = resolve(loc, a)
    assert r.set.lidar is False and "other values" in r.notes[0]
    path.unlink()
    with pytest.raises(UnknownSet):
        resolve(loc, a)


def test_asking_never_writes(tmp_path):
    store, (a, b) = _store(tmp_path, "m1_1v5r", None)
    loc = open_existing(store)
    new_set(loc, "all", "mine")
    assign(loc, b, "mine")
    handler = GuardedHandler()
    register_guarded("guard", Path(store), handler)
    guarded = f"guard://{store}"
    before = tree(Path(store))
    for res in (app.sensor_sets(action="list", store=guarded), app.sensor_sets(action="show", store=guarded, name="mine")):
        assert res.exit_code == 0, res.problems
    assert resolve(open_existing(guarded), a).set.name == "1v5r"
    assert not [c for c in handler.calls if c in GuardedHandler.WRITING]
    assert tree(Path(store)) == before


# -- command ----------------------------------------------------------------------------------------------------
def test_the_python_command_and_its_schema(tmp_path):
    store, (a, b) = _store(tmp_path, "m_1v5r", None)
    sch = schema("sets")
    res = app.sensor_sets(action="list")
    assert res.exit_code == 0 and "runs" not in res.result and [s["name"] for s in res.result["sets"]] == ["1v5r", "all", "gt_offline"]
    assert check(res.result, sch) == []
    res = app.sensor_sets(action="list", store=store)
    assert [(r["set"], r["source"]) for r in res.result["runs"]] == [("1v5r", "config_name"), ("all", "default")] and check(res.result, sch) == []
    new = app.sensor_sets(action="new", store=store, from_name="1v5r", new_name="mine")
    assert new.exit_code == 0 and new.result["file"] == "sets/mine.toml" and check(new.result, sch) == []
    done = app.sensor_sets(action="assign", store=store, run=b, set_name="mine")
    assert done.result["before"] == {"set": "all", "source": "default"} and done.result["after"]["source"] == "assigned"
    assert check(done.result, sch) == []
    shown = app.sensor_sets(action="show", store=store, name="mine")
    assert shown.result["set"]["origin"] == "store" and check(shown.result, sch) == []
    assert "COULD see" in shown.result["border"]
    bad = [app.sensor_sets(action="show"), app.sensor_sets(action="assign", store=store, run=a),
           app.sensor_sets(action="new", store=store, from_name="all"), app.sensor_sets(action="assign", run=a, set_name="all"),
           app.sensor_sets(action="show", name="../x"), app.sensor_sets(action="zap")]
    assert [r.exit_code for r in bad] == [2] * 6


def test_the_command_line(capsys, tmp_path):
    store, (a,) = _store(tmp_path, "m_1v5r")

    def run(*args: str):
        code = cli.main(list(args))
        c = capsys.readouterr()
        return code, (json.loads(c.out) if "--json" in args and c.out.strip() else c.out), c.err

    code, env, _ = run("sets", "list", "--store", store, "--json")
    assert code == 0 and env["command"] == "sets" and env["result"]["runs"][0]["source"] == "config_name"
    assert check(env["result"], schema("sets")) == []
    code, text, _ = run("sets", "show", "1v5r")
    assert code == 0 and "fingerprint" in text and "COULD see" in text
    assert run("sets", "new", "--store", store, "--from", "all", "--name", "mine")[0] == 0
    code, env, _ = run("sets", "assign", "--store", store, "--run", a[:10], "--set", "mine", "--json")
    assert code == 0 and env["result"]["assigned_set"] == "mine"
    code, text, _ = run("sets", "list", "--store", store)
    assert code == 0 and "mine" in text and "(assigned)" in text
    code, env, err = run("sets", "assign", "--store", store, "--run", a, "--set", "nope", "--json")
    assert code == 2 and env["problems"][0]["code"] == "SET_UNKNOWN" and "nope" in err
    assert run("sets", "assign", "--json")[0] == 2  # argparse: missing arguments
    assert run("sets", "show", "../x", "--json")[0] == 2
    code, helped, _ = run("sets", "--help")
    assert code == 0
    assert "COULD see" in helped and "What-if" in helped


def test_the_other_commands_do_not_see_an_assignment(tmp_path):
    """DR-35: `setassign` is no unit; list, validate, combine, compact and gc give what they gave before it."""
    store, (a, _b) = _store(tmp_path, "m1", "m2")
    version = sensor_state.list_contents(store=store).result["dataset_versions"][-1]["id"]

    def answers():
        return [sensor_state.list_contents(store=store).result, sensor_state.validate(store=store).result, sensor_state.gc(store=store, dry_run=True).result,
                sensor_state.combine(store=store, versions=[version]).result]
    before = answers()
    assign(open_existing(store), a, "1v5r")
    assert answers() == before
    assert sensor_state.compact(store=store).exit_code == 0 and sensor_state.gc(store=store).exit_code == 0
    assert resolve(open_existing(store), a).source == "assigned"


def test_an_appended_run_takes_over_the_assignment_until_it_has_its_own(tmp_path):
    store, (a,) = _store(tmp_path, "foo")
    loc = open_existing(store)
    assign(loc, a, "gt_offline")
    old = json.loads(loc.read_bytes(loc.path("runs", a, "manifest.json")))
    ids = [a]
    for new in ("b" * 32, "c" * 32):  # twice appended
        FsStore(loc, None, None).commit("run", new, {**old, "run_id": new, "config_name": "1v5r", "appended_from": [ids[-1]]}, {"run_name": "x"})  # type: ignore[arg-type]
        ids.append(new)
    r = resolve(loc, ids[-1])  # before the rule of the config name
    assert (r.set.name, r.source) == ("gt_offline", "assigned") and a[:8] in r.notes[0]
    assign(loc, ids[-1], "all")
    assert resolve(loc, ids[-1]).set.name == "all" and resolve(loc, ids[-1]).notes == () and resolve(loc, ids[1]).set.name == "gt_offline"


@pytest.mark.parametrize("broken", [None, "[sensor_set\n"])
def test_a_lost_or_broken_set_file_blocks_neither_list_nor_assign(tmp_path, broken):
    store, (a, b) = _store(tmp_path, "m1", "m2")
    loc = open_existing(store)
    new_set(loc, "all", "mine")
    assign(loc, a, "mine")
    path = Path(store) / "sets" / "mine.toml"
    path.unlink()
    if broken is not None:
        path.write_text(broken, encoding="utf-8")
    res = app.sensor_sets(action="list", store=store)
    assert res.exit_code == 0 and check(res.result, schema("sets")) == []
    runs = {r["run_id"]: r for r in res.result["runs"]}
    assert runs[a]["set"] == "mine" and "mine" in runs[a]["problem"] and "problem" not in runs[b]
    with pytest.raises(SetError):
        resolve(loc, a)  # asking still refuses
    done = app.sensor_sets(action="assign", store=store, run=a, set_name="all")
    assert done.exit_code == 0 and done.result["before"]["set"] == "mine" and done.result["before"]["problem"] and resolve(loc, a).set.name == "all"

"""The facts per sensor (DR-34): `object_camera_part`, `object_radar_point`, `recording_sensors`. A mask over them gives the totals a
build with only those sensors would give; a sensor that is not there stays unknown."""

from __future__ import annotations

import dataclasses

import duckdb
import numpy as np
import pyarrow as pa
import pytest
from helpers import CUBE, NS, all_specs, manifest, moving_scene, object_rows, reader_of, table, tree
from sensor_mask import CAMERA, RADAR, VISIBILITY, differences, masked, missing

import sensor_state
from sensor_state import config
from sensor_state.core import planner
from sensor_state.core.errors import PlanError
from sensor_state.core.model import PointSet
from sensor_state.facts.object_camera_part import pack
from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    box,
    camera_at,
    ego_at,
    lidar_points,
    radar_points,
    scale_scene,
)
from sensor_state.store.validate import _part_problems

NEW = ["object_radar_point", "frame_radar", "recording_sensors", "object_camera_part", "frame_camera"]


def build(out, *scenes, **kw):
    res = sensor_state.build(out=str(out), reader=reader_of(*scenes), **kw)
    assert res.exit_code == 0, res.problems
    return res


def only_cameras(*names):
    return ["facts.object_camera.cameras=[" + ", ".join(f'"{n}"' for n in names) + "]"]


def with_radars(scene: SceneRecording, ids) -> SceneRecording:
    """The same recording as if only these radars had been in the car; a frame in which they all are silent has no radar sample."""
    def keep(ps: PointSet | None) -> PointSet | None:
        if ps is None:
            return None
        m = [v in ids for v in ps.columns["sensor_id"].tolist()]
        return PointSet({k: v[m] for k, v in ps.columns.items()}) if any(m) else None
    return dataclasses.replace(scene, frames=[dataclasses.replace(f, radar=keep(f.radar)) for f in scene.frames])


def two_camera_scene() -> SceneRecording:
    """Car 1 at (20, 0) behind car 2 at (10, 0). `b_front` looks ahead from the origin: the whole of car 1 in its image, all of it hidden.
    `a_side` stands 8 m to the right and has car 1 at the edge of its image: a part of it, nothing hidden. So the best camera is
    `b_front` with both, and `a_side` alone gives another answer. Then: a car behind (in no image), one without a track, an ignore region."""
    labels = [box(1, (20.0, 0.0, 0.0), CUBE), box(2, (10.0, 0.0, 0.0), (2.0, 4.0, 4.0)), box(3, (-20.0, 0.0, 0.0), CUBE),
              box(None, (15.0, 5.0, 0.0), CUBE, instance="no-track"), box(4, (20.0, 0.0, 0.0), CUBE, kind="ignore", instance="ign")]
    return SceneRecording(key="7" * 64, frames=[SceneFrame(NS, labels, ego_at(), radar_points([]), lidar_points([(-20.0, 0.0, 0.0)] * 6))],
                          cameras={"b_front": camera_at(), "a_side": camera_at((0.0, -8.0, 0.0), yaw_deg=-23.0)})


def busy_scene() -> SceneRecording:
    """Forty cars, four radars with a sample 20 ms before the label, a driving and turning ego, three cameras: many cases at once."""
    s = scale_scene(3, frames=4, objects=40)
    for f in s.frames:
        assert f.ego is not None
        f.offsets_ms, f.ego = {"radar": -20.0}, dataclasses.replace(f.ego, yaw_rate_deg_s=5.0)
    s.cameras = {"front": camera_at((1.5, 0.0, 1.4)), "left": camera_at((1.0, 1.0, 1.0), yaw_deg=90.0), "wide": camera_at((1.5, 0.3, 1.4), focal=250.0)}
    return s


def check(out, got, camera_from=None, radar_from=None):
    """``got`` equals the totals of the store(s) built with only these sensors."""
    bad = differences(camera_from or out, got, "object_camera", CAMERA) + differences(radar_from or out, got, "object_radar", RADAR)
    bad += differences(camera_from or radar_from or out, got, "object_visibility", VISIBILITY)
    assert not bad, bad[:10]


@pytest.mark.parametrize("scene", [two_camera_scene, busy_scene, moving_scene])
def test_all_sensors_give_todays_totals(tmp_path, scene):
    build(tmp_path / "s", scene())
    check(tmp_path / "s", masked(tmp_path / "s"))


@pytest.mark.parametrize(("scene", "names"), [(two_camera_scene, ("a_side",)), (two_camera_scene, ("b_front",)), (two_camera_scene, ("not_there",)),
                                              (two_camera_scene, ("a_side", "not_there")), (busy_scene, ("front",)), (busy_scene, ("left", "wide"))])
def test_a_camera_set_equals_a_build_with_these_cameras(tmp_path, scene, names):
    build(tmp_path / "s", scene())
    build(tmp_path / "one", scene(), overrides=only_cameras(*names))
    check(tmp_path / "s", masked(tmp_path / "s", cameras=names), camera_from=tmp_path / "one")
    for g in NEW:  # what the totals count does not touch the facts per sensor
        assert table(tmp_path / "s", g) == table(tmp_path / "one", g)


def test_the_best_camera_changes_with_the_set_and_so_does_hidden(tmp_path):
    build(tmp_path / "s", two_camera_scene())
    car = next(o["object_key"] for o in object_rows(tmp_path / "s") if o["track_id"] == "1" and o["kind"] == "object")
    blocker = next(o["object_key"] for o in object_rows(tmp_path / "s") if o["track_id"] == "2")
    both, side = masked(tmp_path / "s")[car], masked(tmp_path / "s", cameras=["a_side"])[car]
    assert (both["best_camera"], both["hidden_by_traffic_share"], both["hidden_by_object_key"], both["camera_visibility"]) == ("b_front", 1.0, blocker, "hidden_by_traffic")
    assert (side["best_camera"], side["hidden_by_traffic_share"], side["hidden_by_object_key"], side["camera_visibility"]) == ("a_side", 0.0, None, "partly_visible")
    assert both["outside_image_share"] == 0.0 < side["outside_image_share"] < 0.9


@pytest.mark.parametrize(("scene", "ids"), [(moving_scene, (2,)), (moving_scene, (1, 3)), (busy_scene, (1,)), (busy_scene, (2, 4))])
def test_a_radar_set_equals_a_recording_with_only_these_radars(tmp_path, scene, ids):
    build(tmp_path / "s", scene())
    build(tmp_path / "few", with_radars(scene(), ids))
    check(tmp_path / "s", masked(tmp_path / "s", radars=ids), radar_from=tmp_path / "few")


def test_no_sensors_is_unknown_not_zero(tmp_path):
    build(tmp_path / "s", busy_scene())
    for got in masked(tmp_path / "s", cameras=[], radars=[], lidar=False).values():
        assert (got["camera_status"], got["radar_status"], got["visibility_status"]) == ("no_sensor", "no_sensor", "no_sensor")
        assert all(got[c] is None for c in (*CAMERA, *RADAR, *VISIBILITY) if not c.endswith("_status"))


def test_which_sensors_a_recording_has(tmp_path):
    """No calibration, no radar, no lidar: unknown or no. A radar sample without points is a radar that saw nothing: 0."""
    def rec(key, radar, lidar, cams=None):
        return SceneRecording(key=key * 64, frames=[SceneFrame(NS, [box(1, (20.0, 0.0, 0.0), CUBE)], ego_at(), radar, lidar)], cameras=cams or {})
    far = [(90.0, 0.0, -0.1, 1.0, 1.0, 12, 0.0), (90.0, 0.0, -0.1, 1.0, 1.0, 3, 0.0)]
    scenes = [rec("1", None, None), rec("2", radar_points([]), lidar_points([])), rec("3", radar_points(far), None, {"b": camera_at(), "a": camera_at()})]
    build(tmp_path / "s", *scenes)
    t = table(tmp_path / "s", "recording_sensors")
    assert list(zip(t["cameras"], t["radar_ids"], t["has_lidar"], strict=True)) == [(None, None, False), (None, "", True), ("a,b", "3,12", False)]
    assert table(tmp_path / "s", "object_radar_point")["object_key"] == []
    check(tmp_path / "s", masked(tmp_path / "s"))
    got = list(masked(tmp_path / "s", radars=[3]).values())
    assert sorted((g["radar_status"], g["radar_points"] is None) for g in got) == [("no_sensor", True), ("no_sensor", True), ("no_track", False)]
    assert sensor_state.validate(store=str(tmp_path / "s")).problems == []


def test_a_frame_without_a_radar_sample_is_unknown(tmp_path):
    s = moving_scene()
    s.frames[2].radar = None
    build(tmp_path / "s", s)
    check(tmp_path / "s", masked(tmp_path / "s"))
    got = masked(tmp_path / "s", radars=[1, 2, 3])  # frame 0 has a sample without points: 0 for the totals, silent for a list of radars
    status = [got[o["object_key"]]["radar_status"] for o in object_rows(tmp_path / "s")]
    assert status == ["no_sensor", "ok", "no_track", "no_sensor"]


def test_a_radar_that_is_silent_in_one_frame_is_unknown_there(tmp_path):
    s = busy_scene()
    s.frames[2] = with_radars(dataclasses.replace(s, frames=[s.frames[2]]), (2, 3, 4)).frames[0]
    build(tmp_path / "s", s)
    frames = table(tmp_path / "s", "frame")["frame_key"]
    got, both = masked(tmp_path / "s", radars=[1]), masked(tmp_path / "s", radars=[1, 2])
    for o in object_rows(tmp_path / "s"):
        silent = o["frame_key"] == frames[2]
        assert (got[o["object_key"]]["radar_points"] is None) == silent and both[o["object_key"]]["radar_points"] is not None
    check(tmp_path / "s", masked(tmp_path / "s"))


def test_frame_radar_by_hand(tmp_path):
    build(tmp_path / "s", moving_scene())  # frame 1: radar 1 three points at -0.3 s, radar 2 three at -0.05 s, radar 3 one at -0.1 s; else no point
    t, key = table(tmp_path / "s", "frame_radar"), table(tmp_path / "s", "frame")["frame_key"][1]
    assert list(zip(*t.values(), strict=True)) == [(key, 1, 3, 1, -0.3, -0.3), (key, 2, 3, 1, -0.05, -0.05), (key, 3, 1, 1, -0.1, -0.1)]


def test_a_camera_without_an_image_does_not_count_in_that_frame(tmp_path):
    s = two_camera_scene()
    s.frames = [dataclasses.replace(s.frames[0], time_ns=NS * (i + 1), images=im) for i, im in
                enumerate(({"a_side": -8.0, "b_front": -8.0}, {"a_side": -8.0, "b_front": None}, {"a_side": None, "b_front": None}))]
    build(tmp_path / "s", s)
    t = table(tmp_path / "s", "frame_camera")
    assert t["camera"] == ["a_side", "b_front"] * 3 and t["offset_ms"] == [-8.0, -8.0, -8.0, None, None, None]
    got = masked(tmp_path / "s")
    cars = [got[o["object_key"]] for o in object_rows(tmp_path / "s") if o["track_id"] == "1"]
    assert [c["best_camera"] for c in cars] == ["b_front", "a_side", None] and [c["camera_status"] for c in cars] == ["ok", "ok", "no_sensor"]


def test_listed_sensors_that_a_recording_lacks_are_named(tmp_path):
    build(tmp_path / "s", two_camera_scene(), busy_scene())
    assert missing(tmp_path / "s", cameras=["front", "nowhere"], radars=[1, 77]) == {"camera front": 1, "camera nowhere": 2, "radar 1": 1, "radar 77": 2}


@pytest.mark.parametrize("change", ["facts.object_radar.margin_m=1.0", "facts.object_camera.samples_per_axis=3", 'facts.object_camera.fallback_name="x"'])
def test_different_values_for_totals_and_parts_are_refused_before_the_build(tmp_path, change):
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(busy_scene()), overrides=[change])
    assert res.exit_code == 2 and change.split("=")[0] in res.problems[0].text and "must be equal" in res.problems[0].text
    assert not (tmp_path / "s").exists()
    alone = [change, 'build.facts=["object_radar"]']  # only groups of the build are compared
    assert sensor_state.build(out=str(tmp_path / "t"), reader=reader_of(busy_scene()), overrides=alone).exit_code == 0


def test_the_stand_in_camera_counts_in_every_set(tmp_path):
    fov = [f"facts.{g}.{k}" for g in ("object_camera", "object_visibility", "object_camera_part", "recording_sensors")
           for k in ('fallback_name="x"', "fallback_h_deg=90.0", "fallback_v_deg=50.0")]
    s = two_camera_scene()
    s.cameras = {}
    build(tmp_path / "s", s, overrides=fov)
    assert table(tmp_path / "s", "recording_sensors")["cameras"] == ["fov:x"]
    check(tmp_path / "s", masked(tmp_path / "s", cameras=["front"]))


def test_bits_and_rows_by_hand(tmp_path):
    assert pack(np.ones(125, dtype=bool)) == (2**63 - 1, 2**62 - 1)
    # as in test_camera: x 9..11, y 8.8..10.8, 4 samples per axis; outside where y > x. Sample (a * 4 + b) * 4 + c, a = x, b = y, c = height
    s = SceneRecording(key="d" * 64, frames=[SceneFrame(NS, [box(1, (10.0, 9.8, 0.0), CUBE)], ego_at())], cameras={"front": camera_at(), "rear": camera_at(yaw_deg=180.0)})
    build(tmp_path / "s", s, overrides=[f"facts.{g}.samples_per_axis=4" for g in ("object_camera", "object_visibility", "object_camera_part")])
    t = table(tmp_path / "s", "object_camera_part")
    inside = sum(1 << ((a * 4 + b) * 4 + c) for a in range(4) for b in range(4) for c in range(4) if 9.05 + 0.5 * b <= 9.25 + 0.5 * a)
    assert t["camera"] == ["front"] and t["centre_in_image"] == [True]  # no row for the camera that sees nothing of it
    assert (t["in_lo"][0], t["in_hi"][0]) == (inside & (2**63 - 1), inside >> 63) and (t["hid_lo"], t["hid_hi"]) == ([0], [0])


def test_radar_rows_by_hand(tmp_path):
    build(tmp_path / "s", moving_scene())
    t = table(tmp_path / "s", "object_radar_point")
    odd = next(o["object_key"] for o in object_rows(tmp_path / "s") if o["key_source"] == "instance")
    rows = list(zip(t["point"], t["radar_id"], t["in_box"], t["in_box_moved"], strict=True))
    assert rows == [(0, 1, False, True), (1, 1, False, True), (2, 1, False, True), (3, 2, True, True), (4, 3, True, True), (6, 2, True, None)]
    assert t["object_key"][-1] == odd and t["age_ms"][:1] == pytest.approx([300.0]) and t["dt_s"][3] == -0.05


def test_more_than_125_samples_are_refused(tmp_path):
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(two_camera_scene()), overrides=[f"facts.{g}.samples_per_axis=6" for g in ("object_camera", "object_visibility", "object_camera_part")])
    assert res.exit_code == 1 and any("must be 1 to 5" in p.text for p in res.problems)
    assert manifest(tmp_path / "s")["files"]["object_camera"]["complete"]


def test_rows_have_a_fixed_order_and_files_are_the_same_every_time(tmp_path):
    for name in ("a", "b"):
        build(tmp_path / name, busy_scene())
    files = [{p.split("/", 1)[1]: b for p, b in tree(tmp_path / n).items() if "/objects/" in p} for n in ("a", "b")]
    assert files[0] == files[1]
    at = {k: i for g in ("object", "frame") for i, k in enumerate(table(tmp_path / "a", g)[f"{g}_key"])}
    for g, c in (("object_camera_part", "camera"), ("object_radar_point", "point"), ("frame_radar", "radar_id")):
        t = table(tmp_path / "a", g)
        order = [(at[k], v) for k, v in zip(next(iter(t.values())), t[c], strict=True)]
        assert order == sorted(set(order)) and len(order) >= 16


def test_an_older_store_gets_only_the_new_groups(tmp_path):
    old = [g for g in config.load({f"facts.{n}": s.params for n, s in all_specs().items() if not s.spine}).values["build"]["facts"] if g not in NEW]
    build(tmp_path / "s", busy_scene(), overrides=[f"build.facts={old}".replace("'", '"')])
    before = {p: b for p, b in tree(tmp_path / "s").items() if "/objects/" in p}
    res = build(tmp_path / "s", busy_scene())
    assert res.result["recomputed"] == NEW
    after = tree(tmp_path / "s")
    assert all(after[p] == b for p, b in before.items())
    check(tmp_path / "s", masked(tmp_path / "s"))


def test_every_profile_builds_them_for_all_cameras_with_the_values_of_the_totals():
    params = {f"facts.{n}": s.params for n, s in all_specs().items() if not s.spine}
    for profile in (None, "1v5r", "gt"):
        v = config.load(params, profile=profile).values
        assert set(NEW) <= set(v["build"]["facts"])
        part, cam, vis = v["facts.object_camera_part"], v["facts.object_camera"], v["facts.object_visibility"]
        assert "cameras" not in part and all(part[k] == cam[k] == vis[k] for k in part)
        assert all(v["facts.recording_sensors"][k] == part[k] for k in v["facts.recording_sensors"])
        assert v["facts.object_radar_point"]["margin_m"] == v["facts.object_radar"]["margin_m"]


def test_combine_compact_validate_list_and_views(tmp_path):
    empty = SceneRecording(key="e" * 64, frames=[SceneFrame(NS, [box(1, (20.0, 0.0, 0.0), CUBE)], ego_at())])  # no rows in the new tables
    a = build(tmp_path / "s", busy_scene()).result["dataset_version"]
    b = build(tmp_path / "s", empty).result["dataset_version"]
    both = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b])
    assert both.exit_code == 0 and both.result["rows"]["object_radar_point"] > 50
    appended = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(two_camera_scene()), append="latest")
    assert appended.exit_code == 0, appended.problems
    want = {g: len(table(tmp_path / "s", g)["object_key"]) for g in ("object", "object_camera_part", "object_radar_point")}
    for compacted in (False, True):
        if compacted:
            assert sensor_state.compact(store=str(tmp_path / "s")).exit_code == 0
        con = duckdb.connect()
        con.execute("\n".join(sensor_state.views(store=str(tmp_path / "s")).result["statements"].values()))
        assert {g: con.sql(f"SELECT count(*) FROM {g}").fetchall()[0][0] for g in want} == want
        assert con.sql("SELECT count(*), count(DISTINCT object_key) FROM objects").fetchall() == [(want["object"],) * 2]
        assert not {"radar_id", "camera", "in_lo", "radar_ids"} & {c[0] for c in con.sql("DESCRIBE objects").fetchall()}
        check(tmp_path / "s", masked(tmp_path / "s"))
        done = sensor_state.validate(store=str(tmp_path / "s"))
        assert done.problems == [] and done.result["tables"]["object_radar_point"] == want["object_radar_point"]
    assert sensor_state.list_contents(store=str(tmp_path / "s")).exit_code == 0


def test_validate_finds_double_empty_and_strange_keys():
    con = duckdb.connect()
    def codes(keys, cams):
        t = pa.table({"object_key": pa.array(keys, pa.string()), "camera": pa.array(cams, pa.string())})
        return [p.code for p in _part_problems(con, t, ("object_key", "camera"), {"k1", "k2"}, "t")]
    assert codes(["k1", "k1", "k2"], ["a", "b", "a"]) == [] == codes([], [])
    assert codes(["k1", "k1"], ["a", "a"]) == ["DUPLICATE_KEY"] and codes(["k1"], [None]) == ["EMPTY_KEY"] and codes(["k9"], ["a"]) == ["ROW_SET"]


def test_a_fact_on_such_a_level_must_have_its_key_columns_and_no_row_twice(tmp_path):
    specs = all_specs()
    good = specs["object_camera_part"]
    lost = dataclasses.replace(good, columns=tuple(c for c in good.columns if c.name != "camera"))
    with pytest.raises(PlanError, match="no column camera"):
        planner.check_specs({**specs, good.name: lost}, 1)
    with pytest.raises(PlanError, match="list 'object' in needs"):
        planner.check_specs({**specs, good.name: dataclasses.replace(good, needs=())}, 1)
    twice = dataclasses.replace(good, compute=lambda ctx: {k: [*v, *v] for k, v in good.compute(ctx).items()})
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(two_camera_scene()), fact_specs={**sensor_state.facts.discover(), good.name: twice})
    assert res.exit_code == 1 and any("a key more than once" in p.text for p in res.problems)


def test_the_plan_does_not_guess_the_rows_per_sensor(tmp_path):
    groups = {g["name"]: g for g in build(tmp_path / "s", busy_scene(), dry_run=True).result["groups"]}
    assert groups["object_radar_point"]["estimated_rows"] is None and groups["object_radar"]["estimated_rows"] == 160

"""The product's mask (DR-36): ``objects`` under a sensor set equals a build with only these sensors, in every column."""

from __future__ import annotations

import math
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers import NS, moving_scene, table, tree
from test_sensor_parts import build, busy_scene, only_cameras, two_camera_scene, with_radars

import sensor_state
from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    box,
    camera_at,
    ego_at,
    lidar_points,
    radar_points,
)
from sensor_state.sets import SensorFacts, SensorSet, choose, mask_sql
from sensor_state.sets import apply as sets_apply
from sensor_state.sets.apply import NOT_READY
from sensor_state.store import open_existing, read_unit, view_sql

AGAIN = set(mask_sql.CAMERA_AGAIN)
CUBE = (2.0, 2.0, 2.0)


def _dataset(store: str) -> dict[str, Any]:
    """Manifest of the newest dataset version of the store."""
    unit = read_unit(open_existing(store), "dataset")
    assert unit is not None
    return dict(unit[1])


def opened(store, chosen=None, extra=None, compute=True, **values):
    """A connection whose ``objects`` shows the set made of ``values`` (default: every sensor). ``extra``: more tables of the version."""
    loc = open_existing(str(store))
    unit = read_unit(loc, "dataset")
    assert unit is not None
    manifest = {**unit[1], "files": {**unit[1]["files"], **(extra or {})}}
    con = duckdb.connect()
    for sql in view_sql(loc, manifest, "duckdb").values():
        con.execute(sql)
    facts = SensorFacts(con, loc, manifest, None)
    if chosen is None:
        base: dict[str, Any] = {"name": "t", "cameras": "all", "radars": "all", "lidar": True, **values}
        s = SensorSet(**base)
        chosen = sets_apply._with_notes(sets_apply.Chosen(s, "asked", facts.built.cameras, (), s), facts.built)
    facts.select(chosen)
    if compute:
        facts.ensure()
    return con, facts


def objects(con):
    cur = con.execute("SELECT * FROM objects ORDER BY object_key")
    names = [(d[0], str(d[1])) for d in cur.description]
    return names, cur.fetchall()


def same(a, b, skip=()):
    """Every column of ``objects``: names, types and order equal; whole numbers, words and yes / no identical; reals within 1e-9."""
    (na, ra), (nb, rb) = a, b
    assert na == nb and len(ra) == len(rb) > 0
    bad = []
    for x, y in zip(ra, rb, strict=True):
        for (name, _), u, v in zip(na, x, y, strict=True):
            ok = math.isclose(u, v, rel_tol=1e-9, abs_tol=1e-9) if isinstance(u, float) and isinstance(v, float) else u == v
            if not ok and name not in skip:
                bad.append(f"{name}: {u!r} {v!r}")
    assert not bad, bad[:10]


def frame_table(store, name, level, columns, rows):
    """A table per frame of the one recording of ``store``, written by hand (the entry of its manifest)."""
    t = pa.table({c: pa.array([r[i] for r in rows], typ) for i, (c, typ) in enumerate(columns.items())})
    pq.write_table(t, store / "objects" / f"hand_{name}.parquet")
    key = table(store, "recording")["recording_key"][0]
    empty = t.column(t.num_columns - 1).null_count / t.num_rows if t.num_rows else None
    return {name: {"level": level, "key": "frame_key", "columns": {c: "text" if x == pa.string() else "int" if x == pa.int64() else "real" for c, x in columns.items()}, "params": {},
                   "failed_recordings": [], "recordings": {key: {"file": f"objects/hand_{name}.parquet", "rows": t.num_rows, "unknown_share": {list(columns)[-1]: empty}}}}}


def radar_frames(store, rows):
    return frame_table(store, "frame_radar", "frame", {"frame_key": pa.string(), "radar_id": pa.int64(), "newest_dt_s": pa.float64()}, rows)


def camera_frames(store, rows):
    return frame_table(store, "frame_camera", "frame", {"frame_key": pa.string(), "camera": pa.string(), "offset_ms": pa.float64()}, rows)


def values_of(con, columns, where="TRUE"):
    return con.execute(f"SELECT {columns} FROM objects WHERE {where} ORDER BY object_key").fetchall()


def as_built(store):
    con, _ = opened(store, choose(open_existing(str(store)), mask_sql.Built(_dataset(str(store))["files"]), None, "as-built"))
    return objects(con)


@pytest.fixture
def exact(monkeypatch):
    """Without the two shortcuts: every value comes from the tables per sensor."""
    monkeypatch.setattr(mask_sql.Built, "equals", lambda self, s: False)
    monkeypatch.setattr(mask_sql.Built, "same_radars", lambda self, s: False)


@pytest.mark.parametrize("scene", [two_camera_scene, busy_scene, moving_scene])
def test_every_sensor_gives_the_totals_of_the_build(tmp_path, scene, exact):
    build(tmp_path / "s", scene())
    same(objects(opened(tmp_path / "s")[0]), as_built(tmp_path / "s"))


@pytest.mark.parametrize(("scene", "names"), [(two_camera_scene, ("a_side",)), (two_camera_scene, ("b_front",)), (two_camera_scene, ("not_there",)),
                                              (busy_scene, ("front",)), (busy_scene, ("left", "wide"))])
@pytest.mark.parametrize("batch", [4_000_000, 1])
def test_a_camera_set_equals_a_build_with_these_cameras_in_every_column(tmp_path, scene, names, batch, monkeypatch):
    monkeypatch.setattr(sets_apply, "BATCH_ROWS", batch)
    second = scene()
    second.key = "e" * 64
    build(tmp_path / "s", scene(), second)
    build(tmp_path / "one", scene(), second, overrides=only_cameras(*names))
    con, facts = opened(tmp_path / "s", cameras=names)
    same(objects(con), as_built(tmp_path / "one"))
    assert not any("camera_again" in n for n in facts.notes(facts.current))


@pytest.mark.parametrize(("scene", "ids"), [(moving_scene, (2,)), (moving_scene, (1, 3)), (busy_scene, (1,)), (busy_scene, (2, 4))])
def test_a_radar_set_equals_a_recording_with_only_these_radars(tmp_path, scene, ids):
    build(tmp_path / "s", scene())
    build(tmp_path / "few", with_radars(scene(), ids))
    skip = {"radar_points_total", "radar_offset_ms"}  # of the frame: the whole sample, whatever the set
    same(objects(opened(tmp_path / "s", radars=ids)[0]), as_built(tmp_path / "few"), skip=skip)


def test_lidar_off_is_unknown_and_never_0(tmp_path):
    build(tmp_path / "s", busy_scene())
    con, _ = opened(tmp_path / "s", lidar=False)
    lidar = con.execute("SELECT DISTINCT lidar_status, lidar_points, lidar_length_cover, lidar_blocked_share, seen_by FROM objects").fetchall()
    assert lidar == [("no_sensor", None, None, None, None)]
    assert con.execute("SELECT count(*) FROM objects WHERE confirmed_by_points IS DISTINCT FROM (radar_points_moved >= 3) AND kind = 'object'").fetchall() == [(0,)]


def test_the_radar_history_counts_points_up_to_the_age(tmp_path):
    """moving_scene: three points 300 ms old (only in the moved box), one 50 ms, one 100 ms old, in the frame at 0.1 s."""
    build(tmp_path / "s", moving_scene())
    car = "track_id = '1' AND frame_index = 1"
    got = {age: values_of(opened(tmp_path / "s", radar_max_age_ms=age)[0], "radar_points, radar_points_moved, radar_scans, radar_newest_age_ms", car)[0]
           for age in (300.0, 100.0, 60.0, 10.0)}
    assert [got[a][:3] for a in (300.0, 100.0, 60.0, 10.0)] == [(2, 5, 2), (2, 2, 2), (1, 1, 1), (None, None, None)]  # 10 ms: no radar measured so late
    assert got[60.0][3] == pytest.approx(50.0) and got[10.0][3] is None


def test_a_radar_that_is_silent_in_a_frame_is_unknown_not_0(tmp_path):
    build(tmp_path / "s", moving_scene())
    f = dict(zip(table(tmp_path / "s", "frame")["frame_index"], table(tmp_path / "s", "frame")["frame_key"], strict=True))
    extra = radar_frames(tmp_path / "s", [(f[0], 1, -0.3), (f[1], 1, -0.3), (f[1], 2, -0.05), (f[1], 3, -0.1)])
    seen = lambda **kw: values_of(opened(tmp_path / "s", extra=extra, **kw)[0], "frame_index, radar_status, radar_points", "track_id = '1'")  # noqa: E731
    assert sorted(seen(radars=(2,))) == [(0, "no_sensor", None), (1, "ok", 1), (2, "no_sensor", None)]
    assert sorted(seen(radars=(1, 2))) == [(0, "ok", 0), (1, "ok", 1), (2, "no_sensor", None)]
    assert sorted(seen(radar_max_age_ms=200.0))[0] == (0, "no_sensor", None)  # the only scan is 300 ms old
    assert sorted(seen())[0] == (0, "ok", 0)  # every radar, no age limit: as the totals
    without = {g: {**radar_frames(tmp_path / "s", [])["frame_radar"], "recordings": {}} for g in ("frame_radar", "frame_camera")}
    _, facts = opened(tmp_path / "s", extra=without, radars=(2,))  # a store without the two small tables says so
    assert any("silent" in n for n in facts.notes(facts.current))


def test_a_camera_without_an_image_in_the_frame_does_not_count(tmp_path):
    build(tmp_path / "s", two_camera_scene())
    frame = table(tmp_path / "s", "frame")["frame_key"][0]
    car = "track_id = '1' AND kind = 'object'"
    look = "camera_status, best_camera, cameras_in_view, camera_visibility, hidden_by_traffic_share"
    extra = camera_frames(tmp_path / "s", [(frame, "b_front", None), (frame, "a_side", 3.0)])
    build(tmp_path / "side", two_camera_scene(), overrides=only_cameras("a_side"))
    same(objects(opened(tmp_path / "s", extra=extra)[0]), as_built(tmp_path / "side"), skip=AGAIN)  # b_front has no image: as if it were not there
    assert values_of(opened(tmp_path / "s", extra=extra, cameras=("b_front",))[0], look, car) == [("no_sensor", None, None, None, None)]


def _passing_trucks(seed, frames=60):
    """Two cameras side by side, three tracks at different ranges, a truck that hides them now and then, frames without a label and out of the image."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(frames):
        labels = [box(t, (20.0 + 4 * t, 12.0 * t if rng.random() < 0.15 else 0.4 * t, 0.0), CUBE) for t in (1, 2, 3) if rng.random() < 0.9]
        if rng.random() < 0.6:
            labels.append(box(9, (10.0, float(rng.uniform(-3.5, 3.5)), 0.0), (2.0, float(rng.uniform(1.0, 6.0)), 4.0)))
        out.append(SceneFrame(NS + i * NS // 2, labels, ego_at(), radar_points([]), lidar_points([])))
    return SceneRecording(key=f"{seed}" * 64, frames=out, cameras={"left": camera_at((0.0, 3.0, 0.0)), "right": camera_at((0.0, -3.0, 0.0))})


def test_camera_again_of_another_camera_set_is_that_of_a_build_with_these_cameras(tmp_path):
    """The state over the frames, in SQL, against the loop of the fact: long tracks that are hidden, seen, half hidden and out of the image."""
    scenes = [_passing_trucks(s) for s in (1, 2)]
    build(tmp_path / "s", *scenes)
    for names in (("left",), ("right",)):
        build(tmp_path / names[0], *scenes, overrides=only_cameras(*names))
        want = as_built(tmp_path / names[0])
        same(objects(opened(tmp_path / "s", cameras=names)[0]), want)
        at = [n for n, _ in want[0]].index("camera_again")
        assert len({r[at + 2] for r in want[1]}) > 4 and {r[at] for r in want[1]} >= {True, False}  # several gaps, of different length


def test_the_computed_state_equals_the_stored_one_of_the_build(tmp_path, exact, monkeypatch):
    build(tmp_path / "s", _passing_trucks(3))
    monkeypatch.setattr(mask_sql.Built, "same_cameras", lambda self, s: False)
    same(objects(opened(tmp_path / "s")[0]), as_built(tmp_path / "s"))


def test_camera_again_is_lost_only_in_the_recording_with_a_missing_image_of_the_set(tmp_path):
    other = two_camera_scene()
    other.key = "8" * 64
    build(tmp_path / "s", two_camera_scene(), other, overrides=only_cameras("b_front"))
    files = _dataset(str(tmp_path / "s"))["files"]
    t = table(tmp_path / "s", "frame")
    frame = dict(zip(t["recording_key"], t["frame_key"], strict=True))

    def known(rows, **kw):
        extra = camera_frames(tmp_path / "s", rows)
        entry = next(iter(extra["frame_camera"]["recordings"].values()))
        extra["frame_camera"]["recordings"] = {"7" * 64: entry}
        con, facts = opened(tmp_path / "s", extra=extra, **{"cameras": ("b_front",), **kw})
        got = con.execute("SELECT recording_key[:1], count(camera_again) FROM objects GROUP BY 1 ORDER BY 1").fetchall()
        return dict(got), [n for n in facts.notes(facts.current) if "camera_again" in n]
    every, none = known([(frame["7" * 64], "b_front", 1.0), (frame["7" * 64], "a_side", 1.0)])
    assert every["7"] > 0 and every["8"] > 0 and none == [] and files["frame_camera"]
    lost, note = known([(frame["7" * 64], "b_front", None), (frame["7" * 64], "a_side", 1.0)])
    assert lost == {"7": 0, "8": every["8"]} and len(note) == 1 and "images are missing in 1 of 1" in note[0]
    assert known([(frame["7" * 64], "b_front", 1.0), (frame["7" * 64], "a_side", None)])[0] == every  # not a camera of the set
    # computed for other cameras than those of the build: the same rule
    lost, note = known([(frame["7" * 64], "b_front", 1.0), (frame["7" * 64], "a_side", None)], cameras=("a_side",))
    assert lost["7"] == 0 and lost["8"] > 0 and len(note) == 1 and "images are missing in 1 of 1" in note[0]


def test_the_camera_range_ends_the_view_and_the_thresholds_are_those_of_the_set(tmp_path):
    from sensor_state.sets import Thresholds

    build(tmp_path / "s", busy_scene())
    near, _ = opened(tmp_path / "s", camera_range_m=30.0)
    assert {v for (v,) in values_of(near, "camera_visibility", "distance_m > 30 AND kind = 'object'")} == {"outside_view"}
    assert values_of(near, "best_camera, outside_image_share") == values_of(opened(tmp_path / "s")[0], "best_camera, outside_image_share")
    strict, _ = opened(tmp_path / "s", thresholds=Thresholds(outside_view_share=0.0))
    assert {v for (v,) in values_of(strict, "camera_visibility", "kind = 'object'")} == {"outside_view"}


def test_a_listed_sensor_that_is_not_there_is_named_with_the_number_of_recordings(tmp_path):
    other = two_camera_scene()
    other.key, other.cameras = "8" * 64, {"b_front": other.cameras["b_front"]}
    build(tmp_path / "s", two_camera_scene(), other)
    _, facts = opened(tmp_path / "s", cameras=("a_side", "b_front"), radars=(9,))
    notes = facts.notes(facts.current)
    assert any("camera a_side" in n and "1 of 2" in n for n in notes) and any("radar 9" in n and "2 of 2" in n for n in notes)
    assert not any("b_front" in n and "missing" in n for n in notes)


def test_a_recording_whose_part_table_failed_is_unknown_not_unseen(tmp_path):
    build(tmp_path / "s", busy_scene())
    files = _dataset(str(tmp_path / "s"))["files"]
    key = table(tmp_path / "s", "recording")["recording_key"][0]
    extra = {g: {**files[g], "failed_recordings": [key]} for g in ("object_camera_part", "object_radar_point")}
    con, _ = opened(tmp_path / "s", extra=extra, cameras=("front",), radars=(1,))
    assert con.execute("SELECT DISTINCT camera_status, camera_visibility, radar_status, radar_points FROM objects").fetchall() == [(None, None, None, None)]


def test_a_question_that_was_not_announced_fails_and_other_columns_cost_nothing(tmp_path):
    build(tmp_path / "s", busy_scene())
    con, facts = opened(tmp_path / "s", cameras=("front",), compute=False)
    assert con.execute("SELECT count(*), count(DISTINCT class) FROM objects WHERE distance_m > 0").fetchall()[0][0] > 0
    with pytest.raises(duckdb.Error, match=NOT_READY.strip(": ")):
        con.execute("SELECT count(*) FROM objects WHERE camera_visibility = 'visible'").fetchall()
    facts.ensure("distance_m < 40 AND class = 'PassengerCar'")
    assert not facts._ready
    facts.ensure("Camera_Visibility = 'visible'")
    assert facts._ready and con.execute("SELECT count(*) FROM objects WHERE camera_visibility = 'visible'").fetchall()
    assert facts.reads_sensors("SELECT o.* FROM label_v o") and facts.reads_sensors("SELECT *, 1 FROM label_v") and not facts.reads_sensors("SELECT count(*), 2 * x_m FROM label_v")


def test_a_small_memory_limit_and_a_locked_connection_are_enough(tmp_path):
    from sensor_state.metrics.selection import lock

    build(tmp_path / "s", busy_scene())
    con, facts = opened(tmp_path / "s", cameras=("front",), radars=(1, 2), compute=False)
    con.execute("SET memory_limit = '100MB'")
    lock(con, str(tmp_path / "s"))
    facts.ensure()
    assert con.execute("SELECT count(best_camera) FROM objects").fetchall()[0][0] > 0


def test_every_masked_column_is_a_column_of_its_group_and_none_is_forgotten():
    """A new column of these groups that depends on a sensor must be put into the mask: this list is the decision."""
    from helpers import all_specs

    specs = all_specs()
    for g, cols in mask_sql.MASKED.items():
        rest = {c.name for c in specs[g].columns} - set(cols) - {"object_key"}
        assert rest == ({"track_age_s", "track_gap_s"} if g == "object_history" else set()), g
        assert set(cols) <= {c.name for c in specs[g].columns}
    for t, cols in mask_sql.NEEDED.items():
        if t in specs:
            assert {k: v for k, v in cols.items()} == {c.name: c.type for c in specs[t].columns if c.name in cols}, t


def test_the_statements_for_other_programs(tmp_path):
    """``views --sensor-set``: ``sensor_view``, ``sensor_lines`` and ``objects`` for one recording; nothing is written."""
    build(tmp_path / "s", two_camera_scene(), busy_scene())
    before = tree(tmp_path / "s")
    res = sensor_state.views(store=str(tmp_path / "s"), sensor_set="1v5r", recording="7" * 64)
    assert res.exit_code == 0 and res.result["file"] is None and tree(tmp_path / "s") == before, res.problems
    assert res.result["order"][-3:] == ["sensor_view", "sensor_lines", "objects"] and res.result["sensor_set"]["name"] == "1v5r"
    con = duckdb.connect()
    for name in res.result["order"]:
        con.execute(res.result["statements"][name])
    assert con.execute("SELECT count(*), count(DISTINCT recording_key) FROM objects").fetchall() == [(5, 1)]
    assert con.execute("SELECT DISTINCT camera_status, lidar_status FROM sensor_view").fetchall() == [("no_sensor", "no_sensor")]  # no camera is named fc1
    car = con.execute("SELECT object_key FROM object WHERE track_id = '1' AND kind = 'object'").fetchall()[0][0]
    lines = con.execute("SELECT sensor_kind, sensor, in_set, status, centre_in_image, round(image_share, 3), hidden_share, points FROM sensor_lines "
                        "WHERE object_key = ? ORDER BY sensor_kind, sensor", [car]).fetchall()
    assert [x[:4] for x in lines] == [("camera", "a_side", False, "ok"), ("camera", "b_front", False, "ok"), ("lidar", "lidar", False, "ok")]
    assert lines[1][4:7] == (True, 1.0, 1.0) and 0.1 < lines[0][5] < 1.0 and lines[0][6] == 0.0 and lines[2][7] == 0
    built = sensor_state.views(store=str(tmp_path / "s"), sensor_set="as-built", recording="7" * 64).result
    assert built["sensor_set"]["source"] == "as_built" and "sensor_lines" in built["statements"]
    for name in built["order"]:
        con.execute(built["statements"][name])
    assert con.execute("SELECT best_camera, lidar_points FROM sensor_view WHERE object_key = ?", [car]).fetchall() == [("b_front", 0)]


def test_the_radar_lines_of_an_object(tmp_path):
    build(tmp_path / "s", moving_scene())
    con, facts = opened(tmp_path / "s", radars=(2,), radar_max_age_ms=60.0)
    con.execute(f"CREATE VIEW sensor_lines AS {mask_sql.sensor_lines_sql(facts.current.set, facts.built)}")
    car = con.execute("SELECT object_key FROM objects WHERE track_id = '1' AND frame_index = 1").fetchall()[0][0]
    got = con.execute("SELECT sensor, in_set, points, points_moved, round(newest_age_ms), points_in_set FROM sensor_lines WHERE object_key = ? AND sensor_kind = 'radar' ORDER BY 1", [car]).fetchall()
    assert got == [("1", False, 0, 3, None, 0), ("2", True, 1, 1, 50.0, 1), ("3", False, 1, 1, 100.0, 0)]


def test_views_refuses_what_it_cannot_do(tmp_path):
    build(tmp_path / "s", two_camera_scene())
    s = str(tmp_path / "s")
    for kw in ({"sensor_set": "all", "dialect": "spark"}, {"sensor_set": "own"}, {"recording": "7" * 64}, {"sensor_set": "all", "recording": "x"}):
        assert sensor_state.views(store=s, **kw).exit_code == 2
    assert sensor_state.views(store=s, sensor_set="nope").problems[0].code == "SET_UNKNOWN"
    assert sensor_state.views(store=s).result["file"].endswith("views.duckdb.sql")

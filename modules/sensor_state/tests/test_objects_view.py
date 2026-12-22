"""The ready-joined view `objects` (README examples are run here)."""

from __future__ import annotations

import math

import duckdb
from helpers import CUBE, OVR, STRAIGHT, lane_scene, lidar_scene, moving_scene, reader_of, table
from helpers import numbered_scene as scene

import sensor_state
from sensor_state import facts
from sensor_state.core.spec import Column, FactSpec
from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    box,
    camera_at,
    ego_at,
    lidar_points,
    radar_points,
)

NS = 1_000_000_000


def connect(store, version=None):
    res = sensor_state.views(store=str(store), version=version)
    assert res.exit_code == 0, res.problems
    con = duckdb.connect()
    con.execute((store / res.result["file"]).read_text(encoding="utf-8"))
    return con


def build(out, *scenes, **kw):
    res = sensor_state.build(out=str(out), reader=reader_of(*scenes), **kw)
    assert res.exit_code == 0, res.problems
    return res.result["dataset_version"]


def test_one_row_per_object_and_no_column_lost(tmp_path):
    build(tmp_path / "s", moving_scene(), lidar_scene())
    con = connect(tmp_path / "s")
    n = len(table(tmp_path / "s", "object")["object_key"])
    assert con.sql("SELECT count(*) FROM objects").fetchall()[0][0] == n  # the joins never multiply or drop rows
    got = [c[0] for c in con.sql("DESCRIBE objects").fetchall()]
    assert len(got) == len(set(got))
    every = [c for g in ("object", "object_motion", "object_path", "object_radar", "object_lidar", "object_camera", "object_visibility", "object_history", "frame", "recording", "track")
             for c in table(tmp_path / "s", g)]
    keys = sum(1 for c in every if c.endswith("_key"))
    distinct_keys = len({c for c in every if c.endswith("_key")})
    assert len(got) == len(every) - (keys - distinct_keys)  # every column once, only repeated key columns merged
    assert {"object_key", "track_key", "recording_key", "frame_key", "direction", "lane_rel", "radar_points", "frame_time_ns"} <= set(got)
    assert "track_label_set" in got and "label_set" in got  # a clash is renamed with the level, never dropped


def test_new_fact_group_and_missing_group(tmp_path):
    extra = FactSpec(name="object_double", version=1, level="object", description="t", needs=("object",),
                     compute=lambda ctx: {"object_key": ctx.keys, "double_x_m": [2 * x for x in ctx.input("object")["x_m"]]},
                     columns=(Column("object_key", "text", "", "key", "never", "derived"), Column("double_x_m", "real", "m", "x2", "never", "t")))
    facts.register(extra)
    try:
        build(tmp_path / "s", moving_scene(), overrides=['build.facts=["object_double"]'])
    finally:
        facts.unregister("object_double")
    con = connect(tmp_path / "s")
    assert con.sql("SELECT double_x_m FROM objects WHERE x_m = 20").fetchall() == [(40.0,)]  # appears by itself
    cols = {c[0] for c in con.sql("DESCRIBE objects").fetchall()}
    assert "radar_points" not in cols and "frame_time_ns" in cols  # a group that was not built is simply not there


def test_combined_version(tmp_path):
    a, b = build(tmp_path / "s", scene("1")), build(tmp_path / "s", scene("2"))
    ab = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b]).result["dataset_version"]
    assert connect(tmp_path / "s", ab).sql("SELECT count(*) FROM objects").fetchall()[0][0] == 6


def test_spark_statement_uses_backticks_and_the_same_joins(tmp_path):
    build(tmp_path / "s", moving_scene())
    sql = sensor_state.views(store=str(tmp_path / "s"), dialect="spark").result["statements"]["objects"]
    assert "`object_key`" in sql and sql.count("LEFT JOIN") >= 6


def _run(tmp_path, rec, facts_, extra=()):
    out = tmp_path / "s"
    res = sensor_state.build(out=str(out), reader=reader_of(rec), overrides=[f"build.facts={facts_}", *extra])
    assert res.exit_code == 0, res.problems
    return connect(out)


def test_example_lane_and_direction(tmp_path):
    rec, _ = lane_scene(STRAIGHT, {1: {i: (15.0 + 5 * i, 3.5, 0.0) for i in range(8)}, 2: {i: (45.0 - 5 * i, 3.5, math.pi) for i in range(8)}})
    con = _run(tmp_path, rec, '["object_path"]')
    got = con.sql("SELECT DISTINCT track_id FROM objects WHERE class = 'PassengerCar' AND direction = 'oncoming' "
                  "AND road_place = 'lane' AND lane_rel = 1 AND distance_m < 40").fetchall()
    assert got == [("2",)]


def test_example_outside_view_confirmed_hidden_and_label_occlusion(tmp_path):
    frame = SceneFrame(NS, [box(1, (30.0, 0.0, 0.0), CUBE, occlusion=0.0), box(2, (10.0, 0.0, 0.0), (2.0, 6.0, 4.0), occlusion=0.0),
                            box(3, (10.0, 12.0, 0.0), CUBE, occlusion=0.0)], ego_at(), radar_points([]), lidar_points([(10.0, 12.0, 0.0)] * 6))
    con = _run(tmp_path, SceneRecording(key="a" * 64, frames=[frame], cameras={"front": camera_at()}),
               '["object_visibility"]', OVR)
    q = lambda sql: con.sql(sql).fetchall()  # noqa: E731
    assert q("SELECT track_id FROM objects WHERE camera_visibility = 'outside_view' AND confirmed_by_points") == [("3",)]
    assert q("SELECT track_id FROM objects WHERE camera_visibility = 'outside_view' AND (lidar_points >= 5 OR radar_points_moved >= 3)") == [("3",)]
    assert q("SELECT track_id FROM objects WHERE camera_visibility = 'hidden_by_traffic'") == [("1",)]
    assert q("SELECT track_id FROM objects WHERE label_occlusion < 0.2 AND hidden_by_traffic_share > 0.8") == [("1",)]


def test_example_camera_again_after_traffic(tmp_path):
    frames = []
    for i, hidden in enumerate([False, True, True, False]):
        labels = [box(1, (20.0, 0.0, 0.0), CUBE)] + ([box(2, (10.0, 0.0, 0.0), (2.0, 6.0, 4.0))] if hidden else [])
        frames.append(SceneFrame(NS + i * NS // 2, labels, ego_at(), radar_points([]), lidar_points([])))
    con = _run(tmp_path, SceneRecording(key="a" * 64, frames=frames, cameras={"front": camera_at()}), '["object_history"]', OVR)
    assert con.sql("SELECT track_id, camera_gap_s FROM objects WHERE camera_again AND camera_gap_s >= 0.5").fetchall() == [("1", 1.0)]

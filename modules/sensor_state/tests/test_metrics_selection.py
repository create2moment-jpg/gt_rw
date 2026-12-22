"""Selection files, the safety rules, the three binds and the messages for people."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from metrics_fixtures import case, hand_run

from sensor_state.core.errors import UsageError
from sensor_state.metrics import selection as sel


@pytest.fixture(scope="module")
def run():
    lab = {"class": "PassengerCar", "distance": 20.0, "road_place": "lane", "lane_rel": 0, "heading": 3.0, "lidar_points": 7}
    return hand_run([case(label=lab, box={"score": 0.9, "distance": 20.0, "road_place": "lane", "lane_rel": 0, "heading": 3.0})],
                    recordings={"r1": {"time_of_day": "Night", "precipitation": "Rain", "meta": {"is_highway": [True]}}})


def part(text: str) -> sel.Selection:
    return sel.from_where(text)


# ------------------------------------------------------------------------------------------------------------------- files
def test_a_file_has_a_header_and_a_condition():
    s = sel.parse_file("-- title: My lane\n-- purpose: cars in\n--   our lane\n-- by: class\n-- read: look at recall\n-- a free note\n"
                       "road_place = 'lane' AND lane_rel = 0\n", "my_lane")
    assert (s.kind, s.name, s.title, s.by, s.read) == (sel.CONDITION, "my_lane", "My lane", "class", "look at recall")
    assert s.purpose == "cars in our lane" and s.notes == ("a free note",) and s.text == "road_place = 'lane' AND lane_rel = 0"


def test_a_complete_select_is_told_by_its_first_word_and_a_column_named_from_x_is_a_condition():
    assert sel.parse_file("-- title: t\nSELECT 1;\n").kind == sel.SELECT
    assert sel.parse_file("-- title: t\nWITH a AS (SELECT 1) SELECT * FROM a").kind == sel.SELECT
    assert sel.parse_file("from_start > 1").kind == sel.CONDITION
    assert sel.parse_file("SELECT 1;").text == "SELECT 1"


def test_an_empty_file_and_a_select_in_where_are_refused():
    with pytest.raises(UsageError, match="only comments"):
        sel.parse_file("-- title: nothing\n", "empty")
    with pytest.raises(UsageError, match="takes a condition"):
        sel.from_where("SELECT 1")


def test_the_shipped_filters_are_the_designed_ones_and_each_has_title_and_purpose():
    assert sel.shipped_names() == ["highway", "in_our_way", "my_lane", "near", "next_lane", "night", "oncoming", "rain"]
    for n in sel.shipped_names():
        s = sel.load_named(n)
        assert s.kind == sel.CONDITION and s.title and s.purpose and s.source == "shipped"
    assert sel.load_named("my_lane").text == "road_place = 'lane' AND lane_rel = 0"
    assert sel.load_named("near").text == "distance_m < 40"


def test_every_shipped_filter_binds_to_the_views(run):
    kinds = {n: sel.bind(run.con, sel.load_named(n), run.views).fact_kind for n in sel.shipped_names()}
    assert kinds["highway"] == sel.SCENE and kinds["rain"] == sel.SCENE and kinds["night"] == sel.SCENE
    assert kinds["my_lane"] == sel.OBJECT and kinds["near"] == sel.OBJECT and kinds["oncoming"] == sel.OBJECT and kinds["in_our_way"] == sel.OBJECT


def test_a_folder_of_the_user_wins_over_the_shipped_filter_and_unknown_names_get_the_closest(tmp_path: Path):
    (tmp_path / "near.sql").write_text("-- title: Very near\ndistance_m < 10\n", encoding="utf-8")
    assert sel.load_named("near", [tmp_path]).text == "distance_m < 10"
    assert sel.load_named("near", [tmp_path]).source == "folder"
    with pytest.raises(UsageError, match="closest: my_lane"):
        sel.load_named("my_lan")
    with pytest.raises(UsageError, match="not a filter name"):
        sel.load_named("../x")
    assert {s.name for s in sel.list_files([tmp_path])} >= {"near", "highway"}


# ----------------------------------------------------------------------------------------------------------------- safety
@pytest.mark.parametrize("text, message", [
    ("true) UNION SELECT 1 FROM v WHERE (true", "no second statement, UNION"),
    ("true); DROP TABLE v; --", "not valid SQL here"),
    ("class IN (SELECT class FROM label_v)", "sub-query"),
    ("count(*) > 1", "cannot be used|aggregate|must be"),
    ("row_number() OVER () > 1", "cannot be used|window|must be"),
    ("true) GROUP BY class HAVING (true", "no second statement, UNION, GROUP BY"),
    ("true) ORDER BY class LIMIT 1 --", "not valid SQL here"),
    ("length(read_text('x.txt')) > 1", "cannot be used|read_text|Table"),
])
def test_text_that_is_not_one_plain_condition_is_refused(run, text, message):
    with pytest.raises(UsageError, match=message):
        sel.bind(run.con, part(text), run.views)


def test_a_wrong_column_names_the_closest_ones(run):
    with pytest.raises(UsageError) as e:
        sel.bind(run.con, part("lane_rell = 0"), run.views)
    assert "unknown column 'lane_rell'" in str(e.value) and "lane_rel" in str(e.value)


def test_a_number_instead_of_yes_or_no_is_refused(run):
    with pytest.raises(UsageError, match="yes/no condition"):
        sel.bind(run.con, part("distance_m + 1"), run.views)


def test_a_trailing_comment_is_harmless(run):
    b = sel.bind(run.con, part("distance_m < 40 -- and the rest is a comment"), run.views)
    assert b.fact_kind == sel.OBJECT
    both = sel.combine([b, sel.bind(run.con, part("lane_rel = 0"), run.views)])
    assert run.con.execute(f"SELECT count(*) FROM label_v WHERE {both}").fetchone()[0] == 1


def test_a_score_condition_is_a_fact_of_boxes_only_and_points_to_the_score_option(run):
    with pytest.raises(UsageError, match="--score"):
        sel.bind(run.con, part("score > 0.5"), run.views)


def test_what_only_labels_have_hides_precision_but_heading_and_bearing_do_not(run):
    lidar = sel.bind(run.con, part("lidar_points > 3"), run.views)
    assert lidar.fact_kind == sel.LABEL_ONLY and lidar.missing_for_boxes == "lidar_points"
    assert sel.explain_label_only([lidar]) == "precision not defined: a false box has no lidar_points"
    for ok in ("abs(heading_to_path_deg) < 10", "abs(bearing_deg) < 30", "in_ego_path IS NOT NULL", "speed_m_s > 1"):
        assert sel.bind(run.con, part(ok), run.views).fact_kind == sel.OBJECT


def test_a_part_on_the_scene_binds_to_the_frame_view_too_and_a_mix_is_noticed(run):
    assert sel.bind(run.con, part("on_highway"), run.views).fact_kind == sel.SCENE
    mixed = sel.bind(run.con, part("on_highway AND lane_rel = 0"), run.views)
    assert mixed.fact_kind == sel.OBJECT and mixed.mixes_scene


def test_a_fact_per_second_that_the_store_does_not_have_says_so(run):
    with pytest.raises(UsageError, match="facts per recording only"):
        sel.bind(run.con, sel.parse_file("-- needs: facts per second\nroundabout_in_s > 0 AND roundabout_in_s <= 10", "approaching"), run.views)


def test_not_on_unknown_stays_unknown(run):
    run.con.execute("CREATE OR REPLACE TEMP TABLE t AS SELECT NULL::VARCHAR AS road_place, NULL::BIGINT AS lane_rel")
    assert run.con.execute("SELECT NOT (road_place = 'lane' AND lane_rel = 0) FROM t").fetchone()[0] is None


def test_complete_select_must_be_one_select_and_runs_read_only(run):
    assert sel.run_select(run.con, "SELECT count(*) AS n FROM label_v", 10)["rows"] == [[1]]
    assert sel.run_select(run.con, "WITH a AS (SELECT 1 AS x) SELECT * FROM a", 10)["columns"] == ["x"]
    for bad in ("SELECT 1; SELECT 2", "DROP TABLE objects", "INSERT INTO objects SELECT * FROM objects", "COPY (SELECT 1) TO 'x.csv'"):
        with pytest.raises(UsageError):
            sel.run_select(run.con, bad)
    big = sel.run_select(run.con, "SELECT * FROM range(25)", 10)
    assert big["n_rows"] == 10 and big["truncated"] is True


# ---------------------------------------------------------------------------------------------------------------------- lock
def test_the_lock_keeps_the_store_readable_and_closes_everything_else(tmp_path: Path):
    inside, outside = tmp_path / "store", tmp_path / "other"
    inside.mkdir()
    outside.mkdir()
    pq.write_table(pa.table({"a": [1, 2, 3]}), inside / "t.parquet")
    pq.write_table(pa.table({"a": [9]}), outside / "t.parquet")
    con = duckdb.connect()
    con.execute(f"CREATE VIEW v AS SELECT * FROM read_parquet('{(inside / 't.parquet').as_posix()}')")
    sel.lock(con, inside)
    assert (con.execute("SELECT sum(a) FROM v").fetchone() or [None])[0] == 6
    for q in (f"SELECT * FROM read_parquet('{(outside / 't.parquet').as_posix()}')", "SELECT * FROM read_text('" + (outside / "x.txt").as_posix() + "')",
              f"COPY (SELECT 1) TO '{(outside / 'w.csv').as_posix()}'",
              "SET enable_external_access = true", "SET allowed_directories = []", "ATTACH 'x.db'"):
        with pytest.raises(duckdb.Error):
            con.execute(q)
    assert not (outside / "w.csv").exists()

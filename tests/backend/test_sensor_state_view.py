"""Sensor state view (card S4.1): the store reader, the query whitelist, the manifest path guard, the player link, the frame / bundle
routes, the switch (off by default, GET only) and the link from a sequence of a run to its recording.
The store is built here from a few rows with DuckDB; no real data, no sensor_state module."""
from __future__ import annotations

import http.client
import json
import os
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import helpers
import pytest
from gtdebug_backend import ext
from gtdebug_backend.api.errors import BadRequest, NotFound
from gtdebug_backend.ext import sensor_state as ROUTES
from gtdebug_backend.sensor_state_view import query as Q
from gtdebug_backend.sensor_state_view import safepath
from gtdebug_backend.sensor_state_view import scene as S
from gtdebug_backend.sensor_state_view.settings import SETTINGS
from gtdebug_backend.settings import registry as R

duckdb = pytest.importorskip("duckdb")
WS = helpers.WS
RK = "a" * 64
RK2 = "b" * 64


# ------------------------------------------------------------------------------------------------ a small store


def _write(con, path: Path, columns: dict[str, str], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns)
    types_ = {"text": "VARCHAR", "int": "BIGINT", "real": "DOUBLE", "bool": "BOOLEAN"}
    con.execute("CREATE OR REPLACE TABLE t (" + ", ".join(f'"{n}" {types_[t]}' for n, t in columns.items()) + ")")
    for r in rows:
        con.execute("INSERT INTO t VALUES (" + ",".join("?" * len(names)) + ")", list(r))
    con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT parquet)")


def make_store(root: Path, *, extra_group: bool = True, manifest_patch=None) -> str:
    """Two recordings, 3 frames each, 2 objects per frame; the group ``object_lidar`` is joined by object_key."""
    con = duckdb.connect(":memory:")
    obj_cols = {"object_key": "text", "recording_key": "text", "frame_key": "text", "track_id": "text", "class": "text",
                "x_m": "real", "y_m": "real", "z_m": "real", "length_m": "real", "width_m": "real", "height_m": "real", "yaw_deg": "real",
                "distance_m": "real", "frame_index": "int"}
    fr_cols = {"frame_key": "text", "recording_key": "text", "frame_time_ns": "int", "frame_index": "int"}
    li_cols = {"object_key": "text", "lidar_points": "int", "lidar_status": "text"}
    files: dict = {}
    obj_rec: dict = {}
    fr_rec: dict = {}
    li_rec: dict = {}
    for rk in (RK, RK2):
        orows, frows, lrows = [], [], []
        for f in range(3):
            fk = f"{rk[:2]}f{f}"
            frows.append((fk, rk, 1_000_000_000 * (f + 1), f))
            for k, cls in enumerate(("Car", "Pedestrian")):
                ok = f"{rk[:2]}o{f}{k}"
                orows.append((ok, rk, fk, f"tid{k}", cls, 10.0 + 10 * k + f, 0.0, 0.8, 4.0, 2.0, 1.6, 0.0, 10.0 + 10 * k + f, f))
                lrows.append((ok, None if (f == 2 and k == 1) else 5 + k, "no_points" if (f == 2 and k == 1) else "ok"))
        _write(con, root / "datasets" / "v1" / "object" / f"{rk}.parquet", obj_cols, orows)
        _write(con, root / "datasets" / "v1" / "frame" / f"{rk}.parquet", fr_cols, frows)
        _write(con, root / "datasets" / "v1" / "object_lidar" / f"{rk}.parquet", li_cols, lrows)
        obj_rec[rk] = {"file": f"datasets/v1/object/{rk}.parquet", "rows": len(orows)}
        fr_rec[rk] = {"file": f"datasets/v1/frame/{rk}.parquet", "rows": len(frows)}
        li_rec[rk] = {"file": f"datasets/v1/object_lidar/{rk}.parquet", "rows": len(lrows)}
    files["object"] = {"level": "object", "key": "object_key", "columns": obj_cols, "recordings": obj_rec, "complete": True, "spine": True}
    files["frame"] = {"level": "frame", "key": "frame_key", "columns": fr_cols, "recordings": fr_rec, "complete": True}
    if extra_group:
        files["object_lidar"] = {"level": "object", "key": "object_key", "columns": li_cols, "recordings": li_rec, "complete": True,
                                 "unknown_share": {"lidar_points": 0.08}, "params": {"margin_m": 0.1, "ground_clearance_m": 0.15}}
    manifest = {"files": files, "recordings": {"n": 2}}
    if manifest_patch:
        manifest_patch(manifest)
    (root / "datasets" / "v1").mkdir(parents=True, exist_ok=True)
    (root / "datasets" / "v1" / "manifest.json").write_text(json.dumps(manifest))
    (root / "catalog").mkdir(exist_ok=True)
    (root / "catalog" / "v1.json").write_text(json.dumps({"kind": "dataset", "id": "v1", "created_utc": "2026-01-01", "manifest": "datasets/v1/manifest.json"}))
    (root / "store.json").write_text(json.dumps({"layout_version": "2.0"}))
    con.close()
    return "v1"


# ------------------------------------------------------------------------------------------------ the app and the settings


class Env:
    def __init__(self, tmp_path: Path, **values: str) -> None:
        env = {"GTWB_SENSOR_STATE_ENABLED": "1", **{f"GTWB_SENSOR_STATE_{k.upper()}": v for k, v in values.items()}}
        self.prev = R.set_registry(R.SettingsRegistry(WS, env=env, user_file=str(tmp_path / "u.toml")))
        self.app = types.SimpleNamespace(ext_state={})

    def get(self, route: str, **q):
        return ROUTES.handle(self.app, "GET", [route] if route else [], {k: v for k, v in q.items()}, None)

    def close(self) -> None:
        R.set_registry(self.prev)


@pytest.fixture()
def store(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    make_store(root)
    return root


@pytest.fixture()
def env(tmp_path, store):
    e = Env(tmp_path, store_folder=str(store))
    yield e
    e.close()


# ------------------------------------------------------------------------------------------------ the switch


def test_the_feature_is_off_by_default_and_all_settings_are_locked(tmp_path):
    decl = {d["key"]: d for d in SETTINGS}
    assert decl["sensor_state.enabled"]["default"] is False
    assert all(d.get("locked") and d["description"] for d in SETTINGS)
    prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "u.toml")))
    try:
        app = types.SimpleNamespace(ext_state={})
        root = ROUTES.handle(app, "GET", [], {}, None)
        assert root["enabled"] is False and root["routes"] == [] and "python -m sensor_state build" in root["help"]
        for r in ("rows", "columns", "link", "bundle"):
            with pytest.raises(NotFound, match="switched off"):
                ROUTES.handle(app, "GET", [r], {}, None)
    finally:
        R.set_registry(prev)


def test_only_get_is_answered(env):
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        with pytest.raises(NotFound, match="read only"):
            ROUTES.handle(env.app, m, ["rows"], {}, None)


def test_the_route_is_listed_and_guarded():
    assert "sensor_state" in {e["name"] for e in ext.listing()} if hasattr(ext, "listing") else True
    assert ROUTES.request_guard is not None


# ------------------------------------------------------------------------------------------------ settings and plain messages


def test_a_missing_or_wrong_folder_says_what_to_set(tmp_path):
    e = Env(tmp_path)
    try:
        with pytest.raises(BadRequest, match="store folder is not set") as x:
            e.get("columns")
        assert "python -m sensor_state build" in x.value.message
        st = e.get("")
        assert st["store"]["state"] == "problem" and st["dataset"]["state"] == "not_set"
    finally:
        e.close()
    e = Env(tmp_path, store_folder=str(tmp_path / "nowhere"))
    try:
        with pytest.raises(NotFound, match="does not exist"):
            e.get("rows")
    finally:
        e.close()


def test_an_empty_store_says_how_to_build_one(tmp_path):
    (tmp_path / "s").mkdir()
    e = Env(tmp_path, store_folder=str(tmp_path / "s"))
    try:
        assert e.get("")["store"]["state"] == "empty"
        with pytest.raises(NotFound, match="no finished dataset version"):
            e.get("columns")
    finally:
        e.close()


# ------------------------------------------------------------------------------------------------ the table


def test_versions_recordings_and_columns(env):
    v = env.get("versions")
    assert v["default"] == "v1" and v["versions"][0]["complete"] is True
    recs = env.get("recordings")
    assert {r["recording_key"] for r in recs["recordings"]} == {RK, RK2}
    cols = env.get("columns")
    names = {c["name"] for c in cols["columns"]}
    assert {"class", "lidar_points", "lidar_status", "frame_time_ns"} <= names
    lid = next(c for c in cols["columns"] if c["name"] == "lidar_points")
    assert lid["reason_column"] == "lidar_status" and lid["unknown_share"] == pytest.approx(0.08)
    assert next(g for g in cols["groups"] if g["group"] == "object_lidar")["params"] == {"margin_m": 0.1, "ground_clearance_m": 0.15}
    assert "distance_m" in next(c for c in cols["columns"] if c["name"] == "distance_m")["name"]


def test_paging_and_sorting_are_server_side(env):
    p1 = env.get("rows", cols="class,distance_m", sort="distance_m", dir="desc", limit="5", offset="0")
    assert p1["total"] == 12 and len(p1["rows"]) == 5
    d = [r[p1["columns"].index("distance_m")] for r in p1["rows"]]
    assert d == sorted(d, reverse=True)
    p2 = env.get("rows", cols="class,distance_m", sort="distance_m", dir="desc", limit="5", offset="5")
    assert not {r[0] for r in p1["rows"]} & {r[0] for r in p2["rows"]}
    assert len(env.get("rows", limit="100000")["rows"]) == 12          # the limit is capped, not refused
    assert Q.page("100000", None)[1] <= Q.MAX_LIMIT


def test_filters_use_a_whitelist_and_bound_parameters(env):
    r = env.get("rows", cols="class", f=["class:eq:Car", "distance_m:le:11.5"])
    assert r["total"] == 4                                              # cars at 10 m and 11 m in both recordings
    assert env.get("rows", f=[f"recording_key:eq:{RK}", "class:in:Car,Pedestrian"])["total"] == 6
    assert env.get("rows", f="class:contains:Ped")["total"] == 6
    attacks = ["class:eq:x' OR '1'='1", "class; DROP TABLE t:eq:1", "nope:eq:1", "class:exec:1", "distance_m:lt:abc", "class:lt:1",
               'class"):eq:1']
    for a in attacks:
        try:
            got = env.get("rows", f=a)
        except BadRequest:
            continue
        assert got["total"] == 0, a                                     # a quote in a value is data, never SQL
    with pytest.raises(BadRequest):
        env.get("rows", cols="class,nope")
    with pytest.raises(BadRequest):
        env.get("rows", sort="nope")
    with pytest.raises(BadRequest, match="at most"):
        env.get("rows", f=[f"class:eq:{i}" for i in range(40)])


def test_unknown_values_stay_null_with_their_reason(env):
    r = env.get("rows", cols="lidar_points,lidar_status", f=["lidar_points:unknown"])
    assert r["total"] == 2
    i, j = r["columns"].index("lidar_points"), r["columns"].index("lidar_status")
    assert all(row[i] is None and row[j] == "no_points" for row in r["rows"])           # never 0
    assert env.get("rows", f=["lidar_points:known"])["total"] == 10
    k = env.get("rows", cols="lidar_points", f=["lidar_points:unknown"])                 # the reason column is added on its own
    assert "lidar_status" in k["columns"]


def test_values_for_filter_menus(env):
    v = env.get("values", column="class")
    assert {x["value"]: x["count"] for x in v["values"]} == {"Car": 6, "Pedestrian": 6}
    with pytest.raises(BadRequest, match="range"):
        env.get("values", column="distance_m")
    with pytest.raises(BadRequest):
        env.get("values", column="nope")


def test_one_object_with_all_groups(env):
    d = env.get("object", object_key="aao00")
    groups = {g["group"]: g for g in d["groups"]}
    assert {"object", "object_lidar"} <= set(groups)
    f = next(x for x in groups["object_lidar"]["facts"] if x["name"] == "lidar_points")
    assert f["value"] == 5 and f["unknown"] is False
    u = env.get("object", object_key="aao21")["groups"]
    fu = next(x for g in u if g["group"] == "object_lidar" for x in g["facts"] if x["name"] == "lidar_points")
    assert fu["unknown"] is True and fu["reason"]
    with pytest.raises(NotFound):
        env.get("object", object_key="zzz")
    with pytest.raises(BadRequest):
        env.get("object")


# ------------------------------------------------------------------------------------------------ frame, bundle, link


def test_all_facts_of_all_objects_of_a_frame(env):
    d = env.get("frame", recording_key=RK, frame_key="aaf1")
    assert d["frame_time_ns"] == 2_000_000_000 and d["total"] == 2 and len(d["objects"]) == 2
    o = d["objects"][0]
    assert {"x_m", "yaw_deg", "lidar_points", "lidar_status", "class", "track_id"} <= set(o)
    with pytest.raises(NotFound):
        env.get("frame", recording_key=RK, frame_key="nope")
    with pytest.raises(BadRequest):
        env.get("frame", recording_key=RK)


def test_the_recording_bundle_is_one_bounded_request(env):
    b = env.get("bundle", recording_key=RK, cols="class,lidar_points,x_m")
    assert b["total"] == 6 and len(b["rows"]) == 6 and b["truncated"] is False
    assert {"frame_index", "track_id", "object_key", "class", "lidar_points", "x_m"} <= set(b["columns"])
    fi = b["columns"].index("frame_index")
    assert [r[fi] for r in b["rows"]] == sorted(r[fi] for r in b["rows"])
    with pytest.raises(BadRequest, match="at least one"):
        env.get("bundle", recording_key=RK)
    with pytest.raises(BadRequest, match="at most"):
        env.get("bundle", recording_key=RK, cols=",".join(f"c{i}" for i in range(40)))
    with pytest.raises(BadRequest):
        env.get("bundle", recording_key=RK, cols="nope")
    with pytest.raises(BadRequest):
        env.get("bundle", cols="class")


def test_the_player_link_works_both_ways(env):
    a = env.get("lookup", object_key="aao11")
    assert (a["recording_key"], a["frame_key"], a["track_id"], a["frame_time_ns"]) == (RK, "aaf1", "tid1", 2_000_000_000)
    b = env.get("lookup", recording_key=RK, frame_key="aaf1", track_id="tid1")
    assert b["object_key"] == "aao11"
    c = env.get("lookup", recording_key=RK, frame_time_ns="2000000100", tolerance_ms="5", track_id="tid1")      # by time, as the player knows it
    assert c["object_key"] == "aao11" and c["frame_key"] == "aaf1"
    with pytest.raises(NotFound):
        env.get("lookup", recording_key=RK, frame_time_ns="2500000000", tolerance_ms="5", track_id="tid1")
    with pytest.raises(NotFound):
        env.get("lookup", recording_key=RK, frame_key="aaf1", track_id="nobody")
    with pytest.raises(BadRequest):
        env.get("lookup", recording_key=RK)
    with pytest.raises(BadRequest, match="whole numbers"):
        env.get("lookup", recording_key=RK, frame_time_ns="x", track_id="tid1")


# ------------------------------------------------------------------------------------------------ tolerance of the store


def test_a_store_without_a_group_still_serves_the_table(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    make_store(root, extra_group=False)
    e = Env(tmp_path, store_folder=str(root))
    try:
        names = {c["name"] for c in e.get("columns")["columns"]}
        assert "lidar_points" not in names and "class" in names
        r = e.get("rows", f="class:eq:Car")
        assert r["total"] == 6
        with pytest.raises(BadRequest):
            e.get("rows", cols="lidar_points")
        assert e.get("frame", recording_key=RK, frame_key="aaf0")["total"] == 2
    finally:
        e.close()


def test_a_group_that_gains_a_column_shows_it_without_code(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    con = duckdb.connect(":memory:")

    def patch(m):
        m["files"]["object_lane"] = {"level": "object", "key": "object_key", "columns": {"object_key": "text", "lane": "int"},
                                     "recordings": {RK: {"file": f"datasets/v1/object_lane/{RK}.parquet", "rows": 6}}, "complete": True}
    make_store(root, manifest_patch=patch)
    _write(con, root / "datasets" / "v1" / "object_lane" / f"{RK}.parquet", {"object_key": "text", "lane": "int"},
           [(f"aao{f}{k}", f + k) for f in range(3) for k in range(2)])
    e = Env(tmp_path, store_folder=str(root))
    try:
        assert "lane" in {c["name"] for c in e.get("columns")["columns"]}
        r = e.get("rows", cols="lane", f=[f"recording_key:eq:{RK}", "lane:ge:3"])
        assert r["total"] == 1 and r["rows"][0][r["columns"].index("lane")] == 3
        assert e.get("rows", cols="lane")["total"] == 12            # the recording without the file keeps its rows (lane unknown)
    finally:
        e.close()


def test_with_two_status_columns_the_one_that_is_not_ok_gives_the_reason(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    cols = {"object_key": "text", "speed_status": "text", "speed": "real", "lane": "int", "path_status": "text"}

    def patch(m):
        m["files"]["object_move"] = {"level": "object", "key": "object_key", "columns": cols, "recordings": {RK: {"file": f"datasets/v1/object_move/{RK}.parquet", "rows": 2}}, "complete": True}
    make_store(root, manifest_patch=patch)
    _write(duckdb.connect(":memory:"), root / "datasets" / "v1" / "object_move" / f"{RK}.parquet", cols, [("aao00", "ok", 3.0, None, "out_of_path"), ("aao01", "ok", 3.0, None, "ok")])
    e = Env(tmp_path, store_folder=str(root))
    try:
        def lane(key):
            return next(f for g in e.get("object", object_key=key)["groups"] if g["group"] == "object_move" for f in g["facts"] if f["name"] == "lane")
        assert lane("aao00")["reason"] == "path_status is out_of_path" and lane("aao01")["reason"] == "speed_status is ok"
    finally:
        e.close()


# ------------------------------------------------------------------------------------------------ paths in the manifest


@pytest.mark.parametrize("bad", ["/etc/passwd", "C:/Windows/x.parquet", "../outside.parquet", "datasets/../../x", "a\\b", "a:b", "", "x\x00y"])
def test_a_manifest_path_that_leaves_the_store_is_refused(tmp_path, bad):
    root = tmp_path / "s"
    root.mkdir()

    def patch(m):
        m["files"]["object"]["recordings"][RK]["file"] = bad
    make_store(root, manifest_patch=patch)
    e = Env(tmp_path, store_folder=str(root))
    try:
        with pytest.raises(BadRequest):
            e.get("columns")
    finally:
        e.close()


def test_a_symlink_out_of_the_store_is_refused(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        os.symlink(outside, root / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    with pytest.raises(BadRequest):
        safepath.inside(root, "link/x.parquet")
    assert safepath.inside(root, "datasets/x.parquet").parts[-1] == "x.parquet"


def test_duckdb_cannot_read_outside_the_store(env, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n")
    r = env.get("rows")                                         # opens the reader
    reader = next(iter(env.app.ext_state["sensor_state"]["sensor_state_view"]._readers.values()))
    with pytest.raises(Exception, match=r"(?i)permission|not allowed|disabled|access"):
        reader.con.execute(f"SELECT * FROM read_csv('{secret.as_posix()}')").fetchall()
    assert r["total"] == 12


# ------------------------------------------------------------------------------------------------ the link to a run


def _run(sha: str | None = RK, times=(1_000_000_000, 1_990_000_000, 5_000_000_000)):
    seq = {"id": "s1", "frames": [{"index": 10 + i, "timestamp_ns": t} for i, t in enumerate(times)], **({"split_sha": sha} if sha else {})}
    return types.SimpleNamespace(key="r", manifest={"sequences": [seq]})


def _link(env, run, seq="s1"):
    env.app.store = types.SimpleNamespace(get=lambda k: run)
    return env.get("link", run="r", seq=seq)


def test_a_sequence_finds_its_recording_and_its_frames(env):
    d = _link(env, _run())
    assert d["ok"] is True and d["recording_key"] == RK
    assert [(f["index"], f["frame_key"], f["frame_index"], f["offset_ms"]) for f in d["frames"]] == [(10, "aaf0", 0, 0.0), (11, "aaf1", 1, 10.0)]      # 5 s is no stored frame
    assert [e["frame_index"] for e in d["ego"]] == [0, 1, 2] and d["ego"][0]["ego_x_m"] is None and d["lane"] == {"width_m": None, "max_lanes": None, "extend": None}      # this store has neither
    with pytest.raises(NotFound, match="unknown sequence"):
        _link(env, _run(), "s2")
    with pytest.raises(BadRequest, match="run and seq"):
        env.get("link", run="r")


def test_the_lane_band_and_the_extension_come_from_the_group_that_holds_the_lane(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    params = {"lane_width_m": 3.5, "max_lanes": 3, "ego_min_length_m": 2.0, "extend_min_m": 12.0, "extend_max_m": 60.0, "extend_time_s": 1.5, "extend_turn_deg": 10.0}

    def patch(m):
        m["files"]["object_path"] = {"level": "object", "key": "object_key", "columns": {"object_key": "text", "lane_rel": "int"}, "recordings": {}, "complete": True, "params": params}
    make_store(root, manifest_patch=patch)
    e = Env(tmp_path, store_folder=str(root))
    try:
        lane = _link(e, _run())["lane"]
        assert lane["width_m"] == 3.5 and lane["extend"] == {"min_m": 12.0, "max_m": 60.0, "time_s": 1.5, "turn_deg": 10.0, "path_min_m": 2.0}
        assert _link(e, _run())["ego"][1]["frame_time_ns"] == 2_000_000_000
    finally:
        e.close()


def test_a_sequence_that_cannot_be_matched_says_why(env):
    assert "split hash" in _link(env, _run(None))["reason"]
    d = _link(env, _run("c" * 64))
    assert d["ok"] is False and "not in the sensor state store" in d["reason"]
    assert "within 50 ms" in _link(env, _run(times=(9_000_000_000,)))["reason"]


def test_without_an_integration_the_facts_work_and_no_run_is_offered(tmp_path, store, monkeypatch):
    monkeypatch.setattr(S, "provider", lambda: None)
    e = Env(tmp_path, store_folder=str(store), dataset_folder=str(tmp_path))
    try:
        st = e.get("")
        assert st["integration"] is False and st["dataset"]["state"] == "no_integration" and st["original_run"] is None
        assert e.get("rows")["total"] == 12
    finally:
        e.close()


# ------------------------------------------------------------------------------------------------ over a real HTTP server


class Http:
    """The extension behind the real request parser: what the browser sends (repeated f=, parallel requests)."""

    def __init__(self, tmp_path: Path) -> None:
        from gtdebug_backend.server import App, make_server
        for d in ("runs", "sessions", "frontend"):
            (tmp_path / d).mkdir()
        self.app = App(str(tmp_path / "runs"), str(tmp_path / "sessions"), str(tmp_path / "frontend"), workspace_root=str(tmp_path))
        self.srv = make_server(self.app, port=0)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def get(self, path: str) -> tuple[int, dict]:
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=60)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def http_env(tmp_path, store):
    (tmp_path / "cfg").mkdir()
    (tmp_path / "srv").mkdir()
    e = Env(tmp_path / "cfg", store_folder=str(store))
    srv = Http(tmp_path / "srv")
    yield srv
    srv.close()
    e.close()


def test_every_repeated_filter_reaches_the_table_over_http(http_env):
    """The browser sends one f= per filter ('our lane' alone sends two). Only the last one used to arrive."""
    rows = "/api/x/sensor_state/rows?limit=50"
    only_class = http_env.get(rows + "&f=class:eq:Pedestrian")[1]["total"]
    only_distance = http_env.get(rows + "&f=distance_m:lt:21")[1]["total"]
    assert (only_class, only_distance) == (6, 8)
    for q in ("&f=class:eq:Pedestrian&f=distance_m:lt:21", "&f=distance_m:lt:21&f=class:eq:Pedestrian"):
        st, d = http_env.get(rows + q)
        assert st == 200 and d["total"] == 2 and len(d["rows"]) == 2, q
    st, d = http_env.get(rows + "&f=class:eq:Car&f=distance_m:lt:5")
    assert st == 200 and d["total"] == 0


def test_a_parallel_burst_survives_a_store_change(http_env, store):
    """A new version or an append changes the catalog folder: the reader is replaced while other requests still use it. None may fail."""
    errors: list[str] = []

    def hit(i: int) -> None:
        q = "&version=v1" if i % 2 else ""
        st, d = http_env.get(f"/api/x/sensor_state/rows?limit=5&f=class:eq:Car{q}")
        if st != 200 or d.get("total") != 6:
            errors.append(f"{st} {str(d)[:120]}")

    for _ in range(4):
        os.utime(store / "catalog", None)
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(hit, range(96)))
    assert not errors, errors[:3]


def test_a_request_in_flight_keeps_its_reader_when_the_store_changes(http_env, store, monkeypatch):
    """Request A holds the reader of the old store state; the catalog changes and request B builds a new reader. A must still answer."""
    from gtdebug_backend.sensor_state_view.state import StateReader
    inside, go = threading.Event(), threading.Event()
    real = StateReader.rows
    first = threading.Lock()

    def paused(self, *a, **k):
        if first.acquire(blocking=False):            # only request A waits
            inside.set()
            assert go.wait(30)
        return real(self, *a, **k)
    monkeypatch.setattr(StateReader, "rows", paused)
    box: list = []
    a = threading.Thread(target=lambda: box.append(http_env.get("/api/x/sensor_state/rows?limit=5")))
    a.start()
    assert inside.wait(30)
    os.utime(store / "catalog", ns=(1, 1_700_000_000_000_000_000))      # a new store state: the next request builds a new reader
    assert http_env.get("/api/x/sensor_state/rows?limit=5")[0] == 200
    go.set()
    a.join(30)
    assert box and box[0][0] == 200 and box[0][1]["total"] == 12, box


def test_two_first_opens_of_one_version_share_one_object(store):
    """Readers are matched by the identity of the version: a version opened once as 'newest' and once by id must be one object."""
    from gtdebug_backend.sensor_state_view import catalog as C
    both = threading.Barrier(2, timeout=10)
    real = C.open_version

    def slow(root, version):
        v = real(root, version)
        both.wait()                      # both callers have opened their own copy before either stores it
        return v
    cache = C.VersionCache()
    seen: list = []
    try:
        C.open_version = slow
        ts = [threading.Thread(target=lambda ver=ver: seen.append(cache.get(store, ver))) for ver in (None, "v1")]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
    finally:
        C.open_version = real
    assert len(seen) == 2 and seen[0] is seen[1] and cache.get(store, None) is cache.get(store, "v1") is seen[0]


def test_tables_with_several_rows_per_object_do_not_repeat_objects(tmp_path):
    """Tables per sensor (DR-34 of the module) have the key of the object and many rows for it: never joined, never offered as columns."""
    from gtdebug_backend.sensor_state_view.catalog import open_version
    from gtdebug_backend.sensor_state_view.state import StateReader

    root = tmp_path / "store"
    root.mkdir()

    def patch(manifest):
        con = duckdb.connect(":memory:")
        for group, level, key, extra in (("object_camera_part", "camera_part", "object_key", "camera"), ("frame_radar", "radar_frame", "frame_key", "radar_id")):
            cols, recs = {key: "text", extra: "text"}, {}
            for rk in (RK, RK2):
                keys = [f"{rk[:2]}o{f}{k}" for f in range(3) for k in range(2)] if key == "object_key" else [f"{rk[:2]}f{f}" for f in range(3)]
                rel = f"datasets/v1/{group}/{rk}.parquet"
                _write(con, root / rel, cols, [(k, s) for k in keys for s in ("1", "2", "3")])
                recs[rk] = {"file": rel, "rows": 3 * len(keys)}
            manifest["files"][group] = {"level": level, "key": key, "columns": cols, "recordings": recs, "complete": True}

    make_store(root, manifest_patch=patch)
    r = StateReader(open_version(root, None))
    got = r.frame_facts(RK, "aaf0")
    assert [o["track_id"] for o in got["objects"]] == ["tid0", "tid1"] and got["total"] == 2
    assert not {"camera", "radar_id"} & {c.name for c in r.columns} and "lidar_points" in r.by_name

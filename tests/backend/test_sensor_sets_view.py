"""Sensor sets in the workbench: the sets and the set of each run (through the module's command), assigning one with the guards and the writer lock,
the option on metrics, why and weakspots, the new fact groups in the store reader, and the facts of one object under a set.
A small stand-in for the module answers (it echoes its arguments); the real module is not needed."""
from __future__ import annotations

import json
import threading
import types

import helpers  # noqa: F401  (puts the backend on the path)
import pytest
import test_sensor_state_view as TV
from gtdebug_backend.api.errors import BadRequest, Forbidden, NotFound
from gtdebug_backend.ext import sensor_state as ROUTES
from gtdebug_backend.sensor_state_view import masked as MASKED
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.sensor_state_view import sets as SETS
from gtdebug_backend.sensor_state_view.metrics_run import Busy
from test_sensor_state_metrics import make_env  # noqa: F401  (fixture)

duckdb = pytest.importorskip("duckdb")

FAKE_SETS = '''
import json, os, sys
a = sys.argv[1:]
log = os.environ["FAKE_LOG"]
open(log, "a").write("sets " + " ".join(a) + "\\n")
store = [x[8:] for x in a if x.startswith("--store=")][0]
if a[0] == "list":
    sets = [{"name": n, "origin": "packaged", "values": v} for n, v in (("all", {"cameras": "all", "radars": "all", "lidar": True}), ("1v5r", {"cameras": ["fc1"], "radars": "all", "lidar": False}))]
    print(json.dumps({"action": "list", "sets": sets, "invalid": [], "border": "BORDER", "runs": [
        {"run_id": "r1", "run_name": "model_r1", "config_name": "x_1v5r", "set": "1v5r", "fingerprint": "f", "source": "config_name", "notes": []},
        {"run_id": "r2", "run_name": "model_r2", "config_name": None, "set": "all", "fingerprint": "g", "source": "default", "notes": ["a note"]}]}))
elif a[0] == "assign":
    if "--set=nope" in a:
        print("error: no set nope", file=sys.stderr); sys.exit(2)
    print(json.dumps({"action": "assign", "run_id": "r1", "assigned_set": "all"}))
'''

FAKE_VIEWS = '''
import json, sys
a = sys.argv[1:]
rec = [x[12:] for x in a if x.startswith("--recording=")][0]
name = [x[13:] for x in a if x.startswith("--sensor-set=")][0]
lidar = "NULL" if name == "1v5r" else "7"
st = "'no_sensor'" if name == "1v5r" else "'ok'"
stm = {"sensor_view": f"CREATE OR REPLACE VIEW sensor_view AS SELECT 'KEY' AS object_key, CAST({lidar} AS BIGINT) AS lidar_points, {st} AS lidar_status",
       "sensor_lines": "CREATE OR REPLACE VIEW sensor_lines AS SELECT 'KEY' AS object_key, 'camera' AS sensor_kind, 'fc1' AS sensor, TRUE AS in_set, 'ok' AS status, 0.5 AS image_share"}
print(json.dumps({"statements": stm, "order": ["sensor_view", "sensor_lines"], "file": None, "sensor_set": {"name": name, "cameras": ["fc1"]}}))
'''


@pytest.fixture()
def fake(make_env, tmp_path, monkeypatch):  # noqa: F811
    env = make_env()
    f = tmp_path / "fake_sets.py"
    f.write_text(FAKE_SETS, encoding="utf-8")
    v = tmp_path / "fake_views.py"
    v.write_text(FAKE_VIEWS, encoding="utf-8")
    monkeypatch.setattr(CLI, "SETS", (str(f),))
    monkeypatch.setattr(CLI, "VIEWS", (str(v),))
    monkeypatch.setattr(CLI, "WHY", CLI.METRICS)
    monkeypatch.setattr(CLI, "WEAKSPOTS", CLI.METRICS)
    return env


def _assign(env, **doc):
    return ROUTES.handle(env.app, "POST", ["metrics", "sets", "assign"], {}, json.dumps(doc).encode())


def test_the_sets_and_the_set_of_every_run_are_listed(fake):
    got = fake.get("sets")
    assert [s["name"] for s in got["sets"]] == ["all", "1v5r"] and got["help"] == "BORDER"
    assert [(r["run_id"], r["set"], r["source"]) for r in got["runs"]] == [("r1", "1v5r", "config_name"), ("r2", "all", "default")]
    assert got["parts"] is None and got["old_store"] == ""      # no scene facts in this store: nothing to call old


def test_assigning_a_set_goes_through_the_module_and_refuses_what_is_not_there(fake):
    out = _assign(fake, run_id="r1", set="all")
    assert out["assigned"]["assigned_set"] == "all" and "sets" in out
    assert "assign --store" in fake.log.read_text() and "--run=r1" in fake.log.read_text()
    for doc in ({"run_id": "r1", "set": "../x"}, {"run_id": "r1", "set": "UPPER"}, {"run_id": "zz", "set": "all"}, {"run_id": "r1", "set": "all", "x": 1}, {"set": "all"}):
        with pytest.raises((BadRequest, NotFound)):
            _assign(fake, **doc)
    with pytest.raises(BadRequest, match="no sensor set"):
        _assign(fake, run_id="r1", set="nope")


def test_assigning_waits_for_a_running_match_or_import(fake):
    m = ROUTES.metrics_of(fake.app)
    m.match._state = {"state": "running", "started": 0.0}
    with pytest.raises(Busy, match="matching"):
        _assign(fake, run_id="r1", set="all")
    m.match._state = {"state": "idle"}
    fake.app.ext_state["result_layers"] = {"import": types.SimpleNamespace(state=lambda: {"state": "running"})}
    with pytest.raises(Busy, match="added to the store"):
        _assign(fake, run_id="r1", set="all")


def test_the_set_goes_on_to_metrics_why_and_weakspots(fake):
    for route, extra in (("run", {"text": "x_m > 1"}), ("why", {"text": "x_m > 1"}), ("weakspots", {})):
        doc = fake.post(route, runs=["m1"], sensor_set="1v5r", **extra)
        if route != "weakspots":                                      # why takes the text of a condition; the stand-in echoes its arguments
            assert "--sensor-set=1v5r" in doc["answer"]["args"], route
    with pytest.raises(BadRequest):
        fake.post("run", text="x_m > 1", runs=["m1"], sensor_set="a b")
    first = fake.post("run", text="x_m > 5", runs=["m1"], sensor_set="all")
    other = fake.post("run", text="x_m > 5", runs=["m1"], sensor_set="1v5r")
    assert first["cached"] is False and other["cached"] is False       # another set is another question
    assert "--sensor-set" not in " ".join(fake.post("run", text="x_m > 6", runs=["m1"])["answer"]["args"])


def test_a_store_with_the_new_groups_is_read_as_before(tmp_path):
    root = tmp_path / "s"
    root.mkdir()

    def add(m):
        part = {"level": "camera_part", "key": "object_key", "columns": {"object_key": "text", "camera": "text", "in_lo": "int"}, "recordings": {}, "complete": True}
        m["files"]["object_camera_part"] = part
        m["files"]["object_radar_point"] = {**part, "level": "radar_point"}
        m["files"]["frame_radar"] = {"level": "frame_radar", "key": "frame_key", "columns": {"frame_key": "text", "radar_id": "int"}, "recordings": {}, "complete": True}
    TV.make_store(root, manifest_patch=add)
    e = TV.Env(tmp_path, store_folder=str(root))
    try:
        cols = {c["name"] for c in e.get("columns")["columns"]}
        assert "in_lo" not in cols and "camera" not in cols and "radar_id" not in cols and "lidar_points" in cols
        assert e.get("rows", limit="100")["total"] == 12                 # one row per object, not per camera
        assert {g["group"] for g in e.get("columns")["groups"]} >= {"object_camera_part", "object_radar_point"}
        assert SETS.has_parts(root) is True
    finally:
        e.close()


def test_the_facts_of_an_object_under_a_set(tmp_path, monkeypatch):
    root = tmp_path / "s"
    root.mkdir()
    TV.make_store(root)
    v = tmp_path / "fake_views.py"
    v.write_text(FAKE_VIEWS.replace("KEY", TV.RK[:2] + "o00"), encoding="utf-8")
    monkeypatch.setattr(CLI, "VIEWS", (str(v),))
    monkeypatch.setattr(CLI, "module_source", lambda: tmp_path)
    e = TV.Env(tmp_path, store_folder=str(root))
    try:
        key = TV.RK[:2] + "o00"
        plain = e.get("object", object_key=key)
        assert "sensor" not in plain
        got = e.get("object", object_key=key, sensor_set="1v5r")
        lidar = next(f for g in got["groups"] for f in g["facts"] if f["name"] == "lidar_points")
        assert lidar["value"] is None and lidar["unknown"] and lidar["changed"] and lidar["reason"] == "lidar_status is no_sensor"
        assert got["sensor"]["lines"][0]["sensor"] == "fc1" and got["sensor"]["set"]["name"] == "1v5r"
        other = e.get("object", object_key=key, sensor_set="all")
        assert next(f for g in other["groups"] for f in g["facts"] if f["name"] == "lidar_points")["value"] == 7
        with pytest.raises(BadRequest):
            e.get("object", object_key=key, sensor_set="a b")
        with pytest.raises(BadRequest, match="needs the run"):
            e.get("object", object_key=key, sensor_set="own")
    finally:
        ROUTES._view(e.app)._masked.close()
        e.close()


def test_the_prepared_views_are_kept_per_recording_and_set(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(MASKED.MaskedViews, "_make", lambda self, *a: calls.append(a) or MASKED.Prepared(duckdb.connect(":memory:"), {}, False))
    (tmp_path / "catalog").mkdir()
    m = MASKED.MaskedViews()
    m.get(tmp_path, "v1", "rk", "all", "")
    m.get(tmp_path, "v1", "rk", "all", "")
    m.get(tmp_path, "v1", "rk", "1v5r", "")
    assert len(calls) == 2
    (tmp_path / "sets").mkdir()
    f = tmp_path / "sets" / "mine.toml"
    f.write_text('radars = "all"\n', encoding="utf-8")
    m.get(tmp_path, "v1", "rk", "mine", "")
    m.get(tmp_path, "v1", "rk", "mine", "")
    assert len(calls) == 3
    f.write_text("radars = [1]\n", encoding="utf-8")                  # an edit by hand: the kept connection of the old file must not answer
    m.get(tmp_path, "v1", "rk", "mine", "")
    assert len(calls) == 4
    m.close()


def test_the_set_files_are_part_of_every_cache_key_and_radar_ids_are_text(tmp_path):
    from gtdebug_backend.sensor_state_view.catalog import set_stamp
    (tmp_path / "catalog").mkdir()
    a = set_stamp(tmp_path)
    (tmp_path / "sets").mkdir()
    (tmp_path / "sets" / "x.toml").write_text("lidar = false\n", encoding="utf-8")
    b = set_stamp(tmp_path)
    (tmp_path / "sets" / "x.toml").write_text("lidar = true\n# edited by hand\n", encoding="utf-8")
    assert a != b != set_stamp(tmp_path)
    got = MASKED.plain_set({"name": "m", "radars": [1, 3], "cameras": ["fc1"], "lidar": False})
    assert got["radars"] == ["1", "3"] and got["cameras"] == ["fc1"] and MASKED.plain_set({"radars": "all"})["radars"] == "all"



def test_routes_take_json_only_and_the_set_listing_is_get():
    ok = {"Host": "127.0.0.1:1", "Content-Type": "application/json"}
    app = types.SimpleNamespace(bind_host="127.0.0.1")
    ROUTES.route_guard(app, "POST", ["metrics", "sets", "assign"], ok)
    with pytest.raises(Forbidden):
        ROUTES.route_guard(app, "POST", ["metrics", "sets", "assign"], {**ok, "Content-Type": "text/plain"})
    with pytest.raises(Forbidden):
        ROUTES.route_guard(types.SimpleNamespace(bind_host="0.0.0.0"), "POST", ["metrics", "sets", "assign"], ok)
    assert isinstance(threading.Lock(), type(ROUTES.store_writer(types.SimpleNamespace(ext_state={}))))


def test_frame_facts_bundle_and_table_under_a_set_read_the_masked_values(tmp_path, monkeypatch):
    root = tmp_path / "s"
    root.mkdir()
    TV.make_store(root)
    key = TV.RK[:2] + "o00"
    v = tmp_path / "fake_views.py"
    v.write_text(FAKE_VIEWS.replace("KEY", key), encoding="utf-8")
    monkeypatch.setattr(CLI, "VIEWS", (str(v),))
    monkeypatch.setattr(CLI, "module_source", lambda: tmp_path)
    e = TV.Env(tmp_path, store_folder=str(root))
    try:
        fk = TV.RK[:2] + "f0"
        plain = e.get("frame", recording_key=TV.RK, frame_key=fk)
        masked = e.get("frame", recording_key=TV.RK, frame_key=fk, sensor_set="1v5r")
        pick = lambda d, k: next(o for o in d["objects"] if o["object_key"] == k)  # noqa: E731
        assert pick(plain, key)["lidar_points"] == 5 and pick(masked, key)["lidar_points"] is None
        other = next(o for o in masked["objects"] if o["object_key"] != key)
        assert other["lidar_points"] is not None                         # an object the view does not list keeps its stored value
        assert masked["sensor_set"]["name"] == "1v5r" and "sensor_set" not in plain
        b = e.get("bundle", recording_key=TV.RK, cols="lidar_points,lidar_status", sensor_set="1v5r")
        row = next(r for r in b["rows"] if r[b["columns"].index("object_key")] == key)
        assert row[b["columns"].index("lidar_status")] == "no_sensor" and b["sensor_set"]["name"] == "1v5r"
        t = e.get("rows", cols="lidar_points", f=f"object_key:eq:{key}", sensor_set="all")
        assert t["rows"][0][t["columns"].index("lidar_points")] == 7
    finally:
        ROUTES._view(e.app)._masked.close()
        e.close()

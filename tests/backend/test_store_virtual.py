"""A dataset as a read-only run (store_virtual.py) over HTTP with a fake source: the shapes of a bundle, images and tensors with ETag and
range, nothing on disk, no stale data after a change, bounded memory, strict names, and the switch."""
from __future__ import annotations

import http.client
import json
import os
import struct
import threading
import types
from pathlib import Path
from typing import Any

import pytest
from gtdebug_backend import store_virtual as V
from gtdebug_backend.api.errors import NotFound
from gtdebug_backend.api.protocols import RecordingSource, RunProvider, ScenePoints, SceneRecording
from gtdebug_backend.resources import persist as PS
from gtdebug_backend.resources.disk import DiskCache
from gtdebug_backend.sensor_state_view import runs as RUNS
from gtdebug_backend.sensor_state_view import scene as S
from gtdebug_backend.sensors.derived import frame_context
from gtdebug_backend.sensors.health import image_info_bytes
from gtdebug_backend.server import App, make_server

np = pytest.importorskip("numpy")
KEYS = ("a" * 64, "a" * 12 + "b" * 52)              # the same first characters: the sequence ids must still differ
RUN = "original.train"
JPEG = b"\xff\xd8\xff\xc0" + struct.pack(">HBHHB", 11, 8, 60, 100, 1) + b"\x01\x11\x00" + b"\xff\xd9"
CAM = {"id": "fc1", "image": None, "image_size": [100, 60], "model": "cylindrical", "intrinsics": {"fu": 50.0, "fv": 50.0, "u0": 50.0, "v0": 30.0},
       "R": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], "t": [0.0, 0.0, 1.5]}


class Source:
    def __init__(self) -> None:
        self.stamp, self.decodes, self.k, self.shade = "1", 0, 2000, b"A"
        self.fail: Exception | None = None        # raised by recordings(): a table that cannot be read

    def problems(self):
        return []

    def version(self):
        return self.stamp

    def recordings(self):
        if self.fail is not None:
            raise self.fail
        return [SceneRecording(k, (1_000_000_000, 1_500_000_000, 2_000_000_000), "manual labels") for k in KEYS]

    def model(self):
        f = [{"name": n, "unit": "m", "description": ""} for n in ("x", "y", "z", "intensity")]
        return {"classes": ["Car"], "bev_range": {"x": [-96.0, 192.0], "y": [-48.0, 48.0], "z": [-5.0, 5.0]}, "cameras": [{"id": "fc1", "model": "cylindrical", "image_size": [100, 60]}],
                "sensors": [{"id": "lidar", "kind": "lidar", "frame": "vehicle", "fields": f}, {"id": "radar", "kind": "radar", "frame": "vehicle", "fields": [*f[:3], {"name": "rcs"}]},
                            {"id": "fc1", "kind": "camera", "camera_id": "fc1", "fields": []}]}

    def frame(self, recording_key, frame_time_ns):
        return {"gt": [{"id": 0, "cls": 0, "center": [10.0, 0.0, 0.8], "size": [4.0, 2.0, 1.6], "yaw": 0.0, "track_id": 0, "source_track_id": "77", "ignore": False}],
                "cameras": [dict(CAM)], "ego_pose": [[1, 0, 0, frame_time_ns / 1e9], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}

    def point_sensors(self):
        return ("lidar", "radar")

    def points(self, recording_key, frame_time_ns, sensor):
        self.decodes += 1
        if sensor == "radar":
            return None if frame_time_ns > 1_500_000_000 else ScenePoints("radar", "radar", {"x": [10.0], "y": [0.0], "z": [0.5]})
        x = np.linspace(0, 20, self.k, dtype=np.float32)
        return ScenePoints("lidar", "lidar", {"x": x, "y": x * 0, "z": x * 0 + 1, "intensity": x}, total=self.k)

    def cameras(self, recording_key, frame_time_ns):
        return ["fc1"]

    def calibration(self, recording_key, frame_time_ns):
        return []

    def image(self, recording_key, frame_time_ns, camera):
        if camera != "fc1":
            raise NotFound("no such camera")
        return JPEG + self.shade


class Server:
    src: Any
    cfg: dict
    tmp: Path

    def __init__(self, tmp_path) -> None:
        for d in ("runs", "sessions", "frontend"):
            (tmp_path / d).mkdir()
        self.app = App(str(tmp_path / "runs"), str(tmp_path / "sessions"), str(tmp_path / "frontend"), workspace_root=str(tmp_path))
        self.srv = make_server(self.app, port=0)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def get(self, path, headers=None, method="GET"):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=30)
        try:
            c.request(method, path, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def json(self, path):
        st, _, body = self.get(path)
        return st, json.loads(body)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    src = Source()
    cfg = {"sensor_state.enabled": True, "sensor_state.dataset_folder": str(tmp_path), "sensor_state.split": "train", "sensor_state.cache_mb": 64}
    monkeypatch.setattr(RUNS, "value", lambda k: cfg[k])
    monkeypatch.setattr(S, "provider", lambda: types.SimpleNamespace(make_source=lambda folder, split: src))
    monkeypatch.setattr(RUNS, "CHECK_S", 0.0)
    for d in (RUNS._open, RUNS._checked):
        d.clear()
    RUNS.SOURCE.drop()
    V.POINTS.clear()
    s = Server(tmp_path)
    s.src, s.cfg, s.tmp = src, cfg, tmp_path
    yield s
    s.srv.shutdown()
    s.srv.server_close()
    RUNS._open.clear()
    RUNS.SOURCE.drop()


def seqs(world):
    return [q["id"] for q in world.json(f"/api/runs/{RUN}/manifest")[1]["sequences"]]


def test_the_contracts_are_met():
    assert isinstance(Source(), RecordingSource) and isinstance(RUNS, RunProvider)


def test_the_run_is_listed_and_answers_the_routes_of_a_bundle(world):
    st, rows = world.json("/api/runs")
    assert st == 200 and [(r["run_id"], r["source_kind"], r["num_sequences"], r["num_frames"]) for r in rows] == [(RUN, "original", 2, 6)]
    _, m = world.json(f"/api/runs/{RUN}/manifest")
    assert m["source"]["read_only"] is True and [q["split_sha"] for q in m["sequences"]] == list(KEYS)
    a, b = seqs(world)
    assert a != b and str(world.tmp) not in json.dumps(m)              # no path of this machine
    st, f = world.json(f"/api/runs/{RUN}/frames/{a}/1")
    assert st == 200 and (f["seq_id"], f["index"], f["timestamp_ns"]) == (a, 1, 1_500_000_000) and f["gt"][0]["source_track_id"] == "77"
    assert f["cameras"][0]["image"] == f"images/{a}/000001/fc1.jpeg" and "analysis" in f
    _, ix = world.json(f"/api/runs/{RUN}/frames/{a}/1/tensors")
    assert ix["tensors"]["s0.lidar.points"]["shape"] == [2000, 4] and ix["tensors"]["s0.radar.points"]["shape"] == [1, 4]
    assert set(world.json(f"/api/runs/{RUN}/frames/{a}/2/tensors")[1]["tensors"]) == {"s0.lidar.points"}          # no radar sample: no tensor
    st, _, pts = world.get(f"/api/x/player/runs/{RUN}/frames/{a}/1/points?sensor=lidar&fields=x,y,z,range_m&warm=0")
    head = json.loads(pts[8:8 + struct.unpack("<I", pts[4:8])[0]])
    assert st == 200 and pts[:4] == b"GTPC" and head["count"] == 2000 and head["columns"] == ["x", "y", "z", "range_m"]
    st, box = world.json(f"/api/x/player/runs/{RUN}/frames/{a}/1/box?kind=gt&id=0")
    assert st == 200 and box["stats"]["sensors"]["lidar"]["points"] > 0


def test_a_field_the_sample_lacks_is_nan_and_the_blob_has_the_indexed_bytes(world):
    a = seqs(world)[0]
    t = world.json(f"/api/runs/{RUN}/frames/{a}/0/tensors")[1]["tensors"]["s0.radar.points"]
    st, h, whole = world.get(f"/api/runs/{RUN}/frames/{a}/0/blob")
    assert st == 200 and h["Accept-Ranges"] == "bytes"
    end = t["offset"] + t["nbytes"]
    st, h, part = world.get(f"/api/runs/{RUN}/frames/{a}/0/blob", {"Range": f"bytes={t['offset']}-{end - 1}"})
    assert st == 206 and h["Content-Range"] == f"bytes {t['offset']}-{end - 1}/{len(whole)}" and part == whole[t["offset"]:end]
    row = np.frombuffer(part, "<f4")
    assert row[0] == 10.0 and np.isnan(row[3]) and t["offset"] % 8 == 0
    assert world.get(f"/api/runs/{RUN}/frames/{a}/0/blob", {"Range": f"bytes={len(whole)}-"})[0] == 416


def test_images_have_the_etag_of_their_content(world):
    url = f"/artifacts/{RUN}/images/{seqs(world)[0]}/000000/fc1.jpeg"
    st, h, body = world.get(url)
    assert st == 200 and body == JPEG + b"A" and h["Content-Type"] == "image/jpeg" and "no-cache" in h["Cache-Control"]
    st, _, again = world.get(url, {"If-None-Match": h["ETag"]})
    assert st == 304 and again == b""
    world.src.shade = b"B"                                               # corrected data under the same name
    st, h2, body = world.get(url, {"If-None-Match": h["ETag"]})
    assert st == 200 and body.endswith(b"B") and h2["ETag"] != h["ETag"]
    assert world.get(url, method="HEAD")[2] == b""


@pytest.mark.parametrize("rel", ["manifest.json", "images", "images/../x/000000/fc1.jpeg", "images/SEQ/000000/nope.jpeg", "images/SEQ/000009/fc1.jpeg", "images/SEQ/000000/fc1.png",
                                 "images/SEQ/000000/..%2Ffc1.jpeg", "images/SEQ/000000/C:fc1.jpeg", "tensors/SEQ/000000.bin", "images/other/000000/fc1.jpeg"])
def test_only_the_images_of_its_frames_are_served(world, rel):
    assert world.get(f"/artifacts/{RUN}/" + rel.replace("SEQ", seqs(world)[0]))[0] in (403, 404)


def test_nothing_is_written_to_disk(world, tmp_path):
    tier = PS.configure(disk=DiskCache(str(tmp_path / "cache"), max_bytes=2**30, min_free_bytes=0))
    try:
        a = seqs(world)[0]
        before = sorted(p for d in ("runs", "sessions") for p in (tmp_path / d).rglob("*"))
        for route in (f"/api/x/player/runs/{RUN}/frames/{a}/1/points?sensor=lidar&warm=0", f"/api/x/player/runs/{RUN}/frames/{a}/1/boxes",
                      f"/api/x/player/runs/{RUN}/frames/{a}/1/stats/hist?sensor=lidar&field=z", f"/api/x/player/runs/{RUN}/health?seq={a}&frame=1"):
            assert world.get(route)[0] == 200, route
        assert tier is not None and tier.flush() and tier.usage(max_age_s=0) == {}
        assert sorted(p for d in ("runs", "sessions") for p in (tmp_path / d).rglob("*")) == before
        assert not os.path.exists(world.app.store.get(RUN).path)
    finally:
        PS.reset()


def test_a_changed_dataset_gives_new_data_everywhere(world):
    a = seqs(world)[0]
    r1 = world.app.store.get(RUN)
    assert frame_context(r1, a, 0).clouds["lidar"].k == 2000 and world.app.store.get(RUN) is r1
    world.src.stamp, world.src.k = "2", 300
    r2 = world.app.store.get(RUN)
    assert r2 is not r1 and r2.cache_key != r1.cache_key and frame_context(r2, a, 0).clouds["lidar"].k == 300
    assert not any(k[:3] == r1.cache_key for k in V.POINTS._d)              # the old points are gone at once


def test_points_are_decoded_once_and_the_memory_is_bounded(world, monkeypatch):
    r = world.app.store.get(RUN)
    a, b = seqs(world)
    world.src.decodes = 0
    ts = [threading.Thread(target=r.blob, args=(a, 0)) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    r.tensor_bytes(a, 0, "s0.lidar.points")
    assert world.src.decodes == 2                                           # lidar and radar, once each
    monkeypatch.setattr(V.POINTS, "max_bytes", 70_000)                      # room for two frames of 32 kB
    for q in (a, b):
        for i in range(3):
            r.blob(q, i)
            assert V.POINTS.cost_bytes() <= 70_000
    assert V.POINTS.name == "original.points" and V.POINTS.evictions >= 3
    assert r.tensor(a, 0, "s0.lidar.points").shape == [2000, 4]             # the plain-Python reader works too


def test_the_switch_the_folder_and_a_broken_source(world, monkeypatch):
    world.cfg["sensor_state.enabled"] = False
    assert world.json("/api/runs")[1] == [] and world.get(f"/api/runs/{RUN}/manifest")[0] == 404
    world.cfg["sensor_state.enabled"], world.cfg["sensor_state.dataset_folder"] = True, ""
    assert world.json("/api/runs")[1] == []
    world.cfg["sensor_state.dataset_folder"] = "elsewhere"

    def fail(folder, split):
        raise ValueError("no dataset folder")
    monkeypatch.setattr(S, "provider", lambda: types.SimpleNamespace(make_source=fail))
    rows = world.json("/api/runs")[1]
    assert rows[0]["run_id"] == RUN and "no dataset folder" in rows[0]["error"]


def test_a_bundle_of_the_same_name_wins_and_a_second_root_keeps_the_run(world, tmp_path):
    from gtdebug_backend.multiroot_store import make_multi_root_store
    (tmp_path / "more").mkdir()
    multi = make_multi_root_store(world.app.store, [str(tmp_path / "more")])
    assert multi.run_keys() == [RUN] and multi.list_runs()[0]["storage"] == "original" and multi.get(RUN).virtual
    (tmp_path / "runs" / RUN).mkdir()
    (tmp_path / "runs" / RUN / "manifest.json").write_text("{}")
    assert multi.run_keys() == [RUN] and world.app.store.run_keys() == [RUN]
    assert "error" in world.app.store.list_runs()[0]                        # the (broken) bundle, not the dataset


def test_analyses_over_a_whole_run_say_what_they_need(world):
    st, d = world.json(f"/api/runs/{RUN}/summary")
    assert st == 400 and "Sensor Player" in d["error"]["message"]
    assert image_info_bytes(JPEG)["width"] == 100


def _a_bundle_run(world) -> None:
    import shutil

    from helpers import fixture_runs
    shutil.copytree(os.path.join(fixture_runs({"plain": dict(seed=11, n_seq=1, n_frames=12, images=False, quiet=True)}), "plain"), world.tmp / "runs" / "plain")


@pytest.mark.parametrize("multi", [False, True])
def test_a_table_that_cannot_be_read_costs_the_dataset_run_only(world, multi):
    """The dataset opens but one table is gone: the run list still has the bundles, and the dataset row says why."""
    from gtdebug_backend.multiroot_store import make_multi_root_store
    _a_bundle_run(world)
    world.src.fail = NotFound("table stream_Labels not found")
    if multi:
        (world.tmp / "more").mkdir()
        world.app.store = make_multi_root_store(world.app.store, [str(world.tmp / "more")])
    st, rows = world.json("/api/runs")
    by = {r["run_id"]: r for r in rows}
    assert st == 200 and set(by) == {"plain", RUN}
    assert "num_frames" in by["plain"] and "stream_Labels" in by[RUN]["error"]
    world.src.fail = None                                             # repaired: the run comes back without a restart
    assert world.json("/api/runs")[1][-1].get("num_frames") == 6


def test_a_reader_that_fails_in_its_own_way_is_one_error_row_and_busy_stays_busy(world):
    from gtdebug_backend.guard.deadline import Busy
    world.src.fail = KeyError("frames")
    rows = world.json("/api/runs")[1]
    assert rows[0]["run_id"] == RUN and "KeyError" in rows[0]["error"]
    world.src.fail = Busy("the dataset is still being opened")
    with pytest.raises(Busy):
        RUNS.get(RUN)                                                 # not turned into a lasting 422

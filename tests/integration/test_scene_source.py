"""The reference integration's ``SceneSource`` (integrations/gtwb_integ_ref/scene_source.py) over a fake direct reader: the port is
met, reader errors become plain NotFound answers, a bad folder is a ValueError with what to set, the points keep their units,
and the pieces shared with the bundle export (camera entry, lidar cut) keep their shape. No dataset is needed."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest

WS = Path(__file__).resolve().parents[2]
for p in (WS / "backend", WS / "integrations", WS / "adapters" / "loomy_direct", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gtdebug_backend.api.errors import NotFound  # noqa: E402
from gtdebug_backend.api.protocols import RecordingSource, SceneCamera, ScenePoints, SceneRecording  # noqa: E402
from gtwb_integ_ref import scene_source as SS  # noqa: E402


class SceneError(Exception):
    pass


class FakeReader:
    def __init__(self, folder: str, split: str) -> None:
        if not folder:
            raise ValueError("no such folder")
        self.n = 1

    def recordings(self):
        return {"k" * 64: {}} if self.n else {}

    def camera_ids(self, key, t):
        if key != "k" * 64:
            raise SceneError("this recording is not in the dataset folder")
        return ["fc1"]

    def calibration(self, key, t):
        return [{"id": "fc1", "image_size": [100.0, 60.0], "model": "cylindrical", "intrinsics": {"fu": 1.0, "fv": 1.0, "u0": 0.0, "v0": 0.0},
                 "R": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], "t": [0, 0, 1.5], "offset_ms": 3.0}]

    def image(self, key, t, cam):
        raise OSError("disk gone")

    def points(self, key, t, sensor):
        if sensor == "radar":
            return None
        return {"kind": "lidar", "columns": {"x": [1.0], "y": [2.0], "z": [0.5], "intensity": [9.0], "odd": [1.0]}, "total": 5, "cut": 4, "offset_ms": None}


@pytest.fixture()
def source(monkeypatch):
    mod = types.SimpleNamespace(SceneReader=FakeReader, SceneError=SceneError)
    monkeypatch.setattr(SS, "_reader_module", lambda: mod)
    return SS.make_source("folder", "train")


def test_the_trifocal_views_are_extra_cameras_only_for_looking():
    from gtdebug_loomy_direct import dataset, scene
    assert [c for c, _ in scene.VIEWS] == ["tv_front", "tv_left", "tv_right", "tv_rear", "fc1", "fc1_wide", "fc1_mid", "fc1_far"]
    assert not {c for c, _ in dataset.CAMERAS} & {c for c, _ in dataset.FC1_VIEWS}          # an export asks for the images of CAMERAS: a crop must not be required


def test_the_source_meets_the_port(source):
    assert isinstance(source, RecordingSource)
    assert source.point_sensors() == ("lidar", "radar") and source.problems() == []


def test_calibration_and_points_take_the_api_shapes(source):
    cam = source.calibration("k" * 64, 1)[0]
    assert isinstance(cam, SceneCamera) and cam.image_size == (100, 60) and cam.offset_ms == 3.0
    pts = source.points("k" * 64, 1, "lidar")
    assert isinstance(pts, ScenePoints) and (pts.total, pts.cut) == (5, 4)
    assert pts.units == {"x": "m", "y": "m", "z": "m", "intensity": "0..255"}          # a column without a known unit has none
    assert source.points("k" * 64, 1, "radar") is None


def test_reader_errors_become_plain_not_found_answers(source):
    with pytest.raises(NotFound, match="not in the dataset folder"):
        source.cameras("x" * 64, 1)
    with pytest.raises(NotFound, match="cannot be read"):
        source.image("k" * 64, 1, "fc1")


def test_a_folder_that_cannot_be_read_says_what_to_set(monkeypatch):
    monkeypatch.setattr(SS, "_reader_module", lambda: types.SimpleNamespace(SceneReader=FakeReader, SceneError=SceneError))
    with pytest.raises(ValueError, match="settings of the Sensor state tab"):
        SS.make_source("", "train")


def test_a_dataset_without_recordings_is_a_problem(monkeypatch):
    monkeypatch.setattr(SS, "_reader_module", lambda: types.SimpleNamespace(SceneReader=FakeReader, SceneError=SceneError))
    s = SS.make_source("folder", "train")
    s._reader.n = 0
    assert "no recording" in s.problems()[0]


def test_the_export_pieces_the_view_shares_keep_their_shape():
    from gtdebug_loomy_direct import dataset

    entry = dataset.camera_frame_entry("fc1", {"image_size": [1, 2], "model": "m", "intrinsics": {}, "R": [], "t": [], "extrinsics_source": "e"},
                                       {"timestamp": 7}, None)
    assert list(entry) == ["id", "image", "image_size", "model", "intrinsics", "R", "t", "extrinsics_source", "image_timestamp_ns"]
    assert entry["image"] is None and entry["image_timestamp_ns"] == 7

    class Cloud:
        num_points = 4
        columns: ClassVar[dict[str, list[float]]] = {"x": [1.0, float("nan"), 1e9, 2.0], "y": [0.0, 0.0, 0.0, 3.0]}
    assert dataset.lidar_keep(cast(Any, Cloud())) == [0, 3]      # Cloud: a stand-in with the two attributes the cut reads


def test_a_radar_that_starts_after_the_first_label_is_still_offered(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    import mini_dataset
    src = SS.make_source(str(mini_dataset.write(tmp_path / "d")), "train")
    (rec,) = src.recordings()
    real, first = src._reader.points, rec.frame_times_ns[0]
    monkeypatch.setattr(src._reader, "points", lambda key, t, sensor: None if sensor == "radar" and t == first else real(key, t, sensor))
    assert [s["id"] for s in src.model()["sensors"]] == ["lidar", "radar", "fc1"]
    monkeypatch.setattr(src._reader, "points", lambda key, t, sensor: None if sensor == "radar" else real(key, t, sensor))
    assert [s["id"] for s in src.model()["sensors"]] == ["lidar", "fc1"]


def test_a_recording_in_the_dataset_format_becomes_frames_labels_and_points(tmp_path):
    pytest.importorskip("pyarrow")
    import mini_dataset
    src = SS.make_source(str(mini_dataset.write(tmp_path / "d")), "train")
    assert src.problems() == []
    (rec,) = src.recordings()
    assert isinstance(rec, SceneRecording) and rec.key == mini_dataset.KEY and len(rec.frame_times_ns) == 3 and rec.title == "manual labels · gen5"
    m = src.model()
    assert [c["id"] for c in m["cameras"]] == ["fc1"] and [s["id"] for s in m["sensors"]] == ["lidar", "radar", "fc1"]
    assert [f["name"] for f in m["sensors"][0]["fields"]] == ["x", "y", "z", "intensity"]
    f0, f2 = (src.frame(rec.key, rec.frame_times_ns[i]) for i in (0, 2))
    assert [g["source_track_id"] for g in f0["gt"]] == ["11", "22", "33", "44"] and [g["track_id"] for g in f2["gt"]] == [0, 1, 2, 3]
    assert f2["ego_pose"][0][3] == pytest.approx(10.0) and f0["ego_motion"]["speed"] == pytest.approx(10.0)
    assert f0["cameras"][0]["image_timestamp_ns"] - rec.frame_times_ns[0] == 4_000_000
    lidar = src.points(rec.key, rec.frame_times_ns[0], "lidar")
    assert lidar is not None and lidar.cut == 0 and lidar.total == len(lidar.columns["x"]) == 4 * 40 + 4 * 377
    v = src.version()
    log = next((tmp_path / "d" / "train" / "dataset").glob("*/sample_*/_delta_log"))
    import os
    os.utime(str(log) if os.name != "nt" else "\\\\?\\" + str(log.resolve()), (1, 1))
    assert src.version() != v
    with pytest.raises(NotFound):
        src.frame(rec.key, 5)

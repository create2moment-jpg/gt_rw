"""Data module ``scene_source`` of the reference integration: the original sensor data of one frame for the sensor state view.

The workbench asks for ``make_source(dataset_folder, split)`` (``gtdebug_backend.sensor_state_view.scene``) and gets a
``gtdebug_backend.api.protocols.RecordingSource``. It reads the reference dataset on demand with the direct reader
(``adapters/loomy_direct/gtdebug_loomy_direct/scene.py``, the same functions the bundle export uses) and writes nothing.
A recording is addressed by the store's recording key (the ``split_hash`` of the recording), a frame by the time of its label.
"""
from __future__ import annotations

import os
import sys
from typing import Any

from gtdebug_backend import workspace
from gtdebug_backend.api.errors import NotFound
from gtdebug_backend.api.protocols import SceneCamera, ScenePoints, SceneRecording

LABEL = "reference dataset (Delta tables, PCD point clouds, JPEG images)"
POINT_SENSORS = ("lidar", "radar")
_UNITS = {"x": "m", "y": "m", "z": "m", "intensity": "0..255", "radial_velocity_over_ground": "m/s", "rcs": "dBsm",
          "delta_t": "s", "radial_velocity": "m/s", "signal_to_noise_ratio": "dB"}


def _reader_module() -> Any:
    folder = str(workspace.root() / "adapters" / "loomy_direct")
    if not os.path.isdir(folder):
        raise ValueError("the reader of the original dataset is not installed in this workbench (adapters/loomy_direct is missing)")
    if folder not in sys.path:
        sys.path.append(folder)
    from gtdebug_loomy_direct import scene
    return scene


class DirectSceneSource:
    """``RecordingSource`` over the direct reader. Created once per (dataset folder, split); safe for several threads."""

    def __init__(self, dataset_folder: str, split: str) -> None:
        mod = _reader_module()
        self._error = mod.SceneError
        try:
            self._reader = mod.SceneReader(dataset_folder, split)
        except (ValueError, OSError) as e:
            raise ValueError(f"the dataset folder cannot be read as the reference dataset for split {split!r} ({str(e)[:160]}): "
                             "set the dataset folder and split in the settings of the Sensor state tab") from e

    def version(self) -> str:
        return self._reader.version()

    def recordings(self) -> list[SceneRecording]:
        return [SceneRecording(r["key"], tuple(r["times"]), " · ".join(x for x in (f"{r['label_kind']} labels" if r["label_kind"] else "", r["radar"]) if x))
                for r in self._call(self._reader.recording_list)]

    def model(self) -> dict[str, Any]:
        return self._call(self._reader.sensor_model)

    def frame(self, recording_key: str, frame_time_ns: int) -> dict[str, Any]:
        return self._call(self._reader.frame, recording_key, frame_time_ns)

    def problems(self) -> list[str]:
        try:
            n = len(self._reader.recordings())
        except Exception as e:
            return [f"the recordings of the dataset cannot be read ({str(e)[:160]})"]
        return [] if n else ["the dataset folder holds no recording for this split"]

    def point_sensors(self) -> tuple[str, ...]:
        return POINT_SENSORS

    def _call(self, fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except self._error as e:
            raise NotFound(str(e)) from e
        except (OSError, ValueError, KeyError) as e:
            raise NotFound(f"the original data of this frame cannot be read ({type(e).__name__}: {str(e)[:160]})") from e

    def cameras(self, recording_key: str, frame_time_ns: int) -> list[str]:
        return self._call(self._reader.camera_ids, recording_key, frame_time_ns)

    def calibration(self, recording_key: str, frame_time_ns: int) -> list[SceneCamera]:
        rows = self._call(self._reader.calibration, recording_key, frame_time_ns)
        return [SceneCamera(r["id"], (int(r["image_size"][0]), int(r["image_size"][1])), r["model"], dict(r["intrinsics"]),
                            r["R"], r["t"], r.get("offset_ms")) for r in rows]

    def image(self, recording_key: str, frame_time_ns: int, camera: str) -> bytes:
        return self._call(self._reader.image, recording_key, frame_time_ns, camera)

    def points(self, recording_key: str, frame_time_ns: int, sensor: str) -> ScenePoints | None:
        d = self._call(self._reader.points, recording_key, frame_time_ns, sensor)
        if d is None:
            return None
        cols = d["columns"]
        return ScenePoints(sensor, d["kind"], cols, {k: _UNITS[k] for k in cols if k in _UNITS}, int(d["total"]), int(d["cut"]), d.get("offset_ms"))


def make_source(dataset_folder: str, split: str) -> DirectSceneSource:
    """Open the dataset (reads the small catalog tables lazily). ``ValueError`` with a plain sentence when it cannot be read."""
    return DirectSceneSource(dataset_folder, split)

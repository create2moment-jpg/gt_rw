"""Reader `synthetic`: small scenes made in code, with answers that can be calculated by hand. For tests and demos.

A scene is plain data (``SceneRecording``). ``SyntheticReader`` hands it out through the reader interface.
``--data NAME`` of the command line picks a built-in scene: ``basic``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sensor_state.core.model import (
    Calibration,
    CameraCalibration,
    DatasetInfo,
    EgoState,
    FrameInfo,
    LabelBox,
    PointSet,
    RecordingInfo,
    RecordingMetadata,
)
from sensor_state.core.spec import LinkConfig, NoParams, ReaderSpec

VERSION = "1"


def ego_at(x: float = 0.0, y: float = 0.0, yaw_rad: float = 0.0, speed: float = 0.0) -> EgoState:
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return EgoState(speed, 0.0, 0.0, rot, np.array([x, y, 0.0]))


def radar_points(rows: Sequence[Sequence[float]]) -> PointSet:
    """rows: (x, y, dt_s, rcs, snr, sensor_id, radial_speed)."""
    a = np.asarray(rows, dtype=float).reshape(-1, 7)
    z = np.zeros(len(a))
    return PointSet(
        {"x_m": a[:, 0], "y_m": a[:, 1], "z_m": z, "dt_s": a[:, 2], "rcs_dbsm": a[:, 3], "snr": a[:, 4],
         "sensor_id": a[:, 5], "radial_speed_m_s": a[:, 6]}
    )


def lidar_points(rows: Sequence[Sequence[float]]) -> PointSet:
    a = np.asarray(rows, dtype=float).reshape(-1, 3)
    return PointSet({"x_m": a[:, 0], "y_m": a[:, 1], "z_m": a[:, 2]})


def camera_at(position: tuple[float, float, float] = (0.0, 0.0, 0.0), yaw_deg: float = 0.0, size: tuple[int, int] = (1000, 500),
              focal: float = 500.0) -> CameraCalibration:
    """A pinhole camera at ``position`` in the car looking along ``yaw_deg`` (0 = forward, left positive), level.
    Principal point in the image centre. With the defaults: 90 degrees across, 53 degrees up and down."""
    a = np.radians(yaw_deg)
    fwd, left = np.array([np.cos(a), np.sin(a), 0.0]), np.array([-np.sin(a), np.cos(a), 0.0])
    rot = np.stack([-left, np.array([0.0, 0.0, -1.0]), fwd], axis=1)  # columns: camera x (right), y (down), z (forward) in the car
    return CameraCalibration(size, (focal, focal), (size[0] / 2, size[1] / 2), rot, np.asarray(position, dtype=float))


def box(track: int | None, center: tuple[float, float, float], size: tuple[float, float, float] = (4.0, 2.0, 1.5),
        yaw_rad: float = 0.0, *, kind: str = "object", cls: str | None = "PassengerCar", instance: str | None = None,
        **kw: Any) -> LabelBox:
    return LabelBox(kind=kind, label_class=cls, source_class=cls, instance_id=instance or f"i{track}", track_id=track,
                    center=center, size=size, yaw_rad=yaw_rad, **kw)


@dataclass
class SceneFrame:
    time_ns: int
    labels: list[LabelBox] = field(default_factory=list)
    ego: EgoState | None = None
    radar: PointSet | None = None
    lidar: PointSet | None = None
    labelled: bool = True
    offsets_ms: Mapping[str, float | None] = field(default_factory=dict)


@dataclass
class SceneRecording:
    key: str
    frames: list[SceneFrame]
    label_kind: str | None = "manual"
    radar_generation: str | None = "gen5"
    fields: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)
    lidar_origin_m: tuple[float, float, float] | None = (0.0, 0.0, 2.0)
    cameras: Mapping[str, CameraCalibration] = field(default_factory=dict)  # by name; empty: no camera calibration
    private: Mapping[str, Any] = field(default_factory=dict)  # data a careless reader would leak: never read


class SyntheticReader:
    def __init__(self, recordings: Sequence[SceneRecording], name: str = "synthetic_scene", version: str = "1",
                 label_set: str = "synthetic_labels_v1", frame_clock: str = "labels") -> None:
        self._label_set = label_set
        self._frame_clock = frame_clock
        self._recs = {r.key: r for r in recordings}
        self._list = list(recordings)
        self._name = name
        digest = hashlib.sha256(version.encode())
        for r in recordings:  # the version follows the content, so a changed scene recomputes the facts
            digest.update(repr((r.key, r.label_kind, r.radar_generation, sorted(r.fields.items(), key=str))).encode())
            for f in r.frames:
                digest.update(repr((f.time_ns, [(b.kind, b.track_id, b.center, b.size, b.yaw_rad) for b in f.labels],
                                    None if f.radar is None else f.radar.n, None if f.lidar is None else f.lidar.n)).encode())
        self._version = digest.hexdigest()[:16]

    def describe(self) -> DatasetInfo:
        return DatasetInfo(self._name, self._version, "synthetic", VERSION, ("camera", "radar", "lidar", "ego"),
                           label_set=self._label_set, frame_clock=self._frame_clock)

    def fingerprint(self, recording_key: str) -> str:
        """Follows the content of this recording only: another recording changing does not change it."""
        r = self._recs[recording_key]
        digest = hashlib.sha256(repr((r.key, r.label_kind, r.radar_generation, sorted(r.fields.items(), key=str),
                                      sorted(r.extra.items(), key=str), r.lidar_origin_m,
                                      [(k, c.image_size_px, c.focal_px, c.principal_px, c.rotation.tolist(), c.translation.tolist(), c.model)
                                       for k, c in sorted(r.cameras.items())])).encode())
        for f in r.frames:
            digest.update(repr((f.time_ns, f.labelled, sorted(f.offsets_ms.items()), f.labels,
                                None if f.ego is None else (f.ego.speed_m_s, f.ego.translation.tolist()),
                                None if f.radar is None else {k: v.tolist() for k, v in f.radar.columns.items()},
                                None if f.lidar is None else {k: v.tolist() for k, v in f.lidar.columns.items()})).encode())
        return digest.hexdigest()[:32]

    def recordings(self) -> list[RecordingInfo]:
        return [RecordingInfo(r.key, r.label_kind, r.radar_generation) for r in self._list]

    def metadata(self, recording_key: str) -> RecordingMetadata:
        r = self._recs[recording_key]
        return RecordingMetadata(dict(r.fields), dict(r.extra))

    def frames(self, recording_key: str) -> list[FrameInfo]:
        out = []
        for i, f in enumerate(self._recs[recording_key].frames):
            offsets: dict[str, float | None] = {"camera": 0.0, "radar": 0.0, "lidar": 0.0, "ego": 0.0}
            if f.radar is None:
                offsets["radar"] = None
            if f.lidar is None:
                offsets["lidar"] = None
            if f.ego is None:
                offsets["ego"] = None
            offsets.update(f.offsets_ms)
            n = {"radar": None if f.radar is None else f.radar.n, "lidar": None if f.lidar is None else f.lidar.n}
            out.append(FrameInfo(i, f.time_ns, f.labelled, offsets, f.ego, n))
        return out

    def labels(self, recording_key: str, frame_index: int) -> list[LabelBox]:
        return list(self._recs[recording_key].frames[frame_index].labels)

    def points(self, recording_key: str, frame_index: int, sensor: str) -> PointSet | None:
        f = self._recs[recording_key].frames[frame_index]
        return {"radar": f.radar, "lidar": f.lidar}.get(sensor)

    def calibration(self, recording_key: str) -> Calibration:
        r = self._recs[recording_key]
        return Calibration(r.lidar_origin_m, dict(r.cameras))


def basic_scene() -> list[SceneRecording]:
    """Two short recordings: a car driving away at 10 m/s with a standing one beside the road."""
    t = [1_000_000_000 + i * 100_000_000 for i in range(3)]
    rows = [(18.0, 0.2, -0.3, 10.0, 20.0, 1, 11.0)] * 3 + [(21.0, 0.0, -0.05, 4.0, 20.0, 2, 10.5), (21.0, 0.0, -0.05, 8.0, 30.0, 2, 11.5)]
    moving = SceneRecording(
        key="a" * 64,
        fields={"time_of_day": ["Day"], "precipitation": ["None"], "is_tunnel": [False]},
        frames=[
            SceneFrame(t[i], [box(1, (20.0 + i, 0.0, 0.75)), box(2, (15.0, 6.0, 0.75))], ego_at(),
                       radar_points(rows if i == 1 else []), lidar_points([]))
            for i in range(3)
        ],
    )
    other = SceneRecording(
        key="b" * 64,
        radar_generation="gen7",
        label_kind="auto",
        fields={"time_of_day": ["Day", "Night"], "is_tunnel": [False, True]},
        frames=[SceneFrame(t[i], [box(None, (30.0, 0.0, 0.75))], ego_at(), radar_points([]), lidar_points([])) for i in range(2)],
    )
    return [moving, other]


def _factory(data: str, params: Any, link: LinkConfig) -> SyntheticReader:
    scenes = {"basic": basic_scene}
    if data not in scenes:
        raise ValueError(f"unknown synthetic scene '{data}', choose one of: {', '.join(scenes)}")
    return SyntheticReader(scenes[data](), name=f"synthetic_{data}", version=f"{VERSION}")


READER = ReaderSpec(
    name="synthetic",
    version=VERSION,
    description="Small scenes made in code with answers known by hand (--data basic).",
    factory=_factory,
    params=NoParams,
)

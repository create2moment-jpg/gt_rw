"""Reader-neutral data records. Readers produce them, fact functions read them.

Units: metres, seconds, nanoseconds, degrees for output; yaw of a box in radians here (as labels give it).
Car coordinates at the label time: x forward, y left, z up, rear axle on the ground.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SENSORS = ("camera", "radar", "lidar", "ego")
# Canonical point columns a reader must deliver (units in the name).
RADAR_COLUMNS = ("x_m", "y_m", "z_m", "dt_s", "rcs_dbsm", "snr", "sensor_id", "radial_speed_m_s")
LIDAR_COLUMNS = ("x_m", "y_m", "z_m")


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    version: str  # identifies the content; a different version recomputes every fact group
    reader: str
    reader_version: str
    sensors: tuple[str, ...]
    label_set: str = "labels"  # label stream + its version: two label sets never share a key (DR-04)
    frame_clock: str = "labels"  # the stream whose times define the frames (one per frame table)


@dataclass(frozen=True)
class RecordingInfo:
    recording_key: str
    label_kind: str | None  # manual, auto
    radar_generation: str | None  # gen5, gen7


@dataclass(frozen=True)
class RecordingMetadata:
    """``fields``: canonical name -> list of the values seen in the recording (see the recording fact).
    ``extra``: allow-listed further metadata, JSON-able, no personal data."""

    fields: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CameraCalibration:
    """One camera. ``model``: ``pinhole``; ``cylinder`` (rectified: u is linear in the horizontal angle, v in y over the
    horizontal distance); ``deformed_cylinder`` (a cylinder up to ``cut_angle_rad`` above and below, a fisheye beyond).

    Camera axes: x right, y down, z forward (along the viewing direction). Pixels: (0, 0) is the top-left corner of the
    image, the image covers [0, width] x [0, height]. ``rotation`` and ``translation`` take camera coordinates to car
    coordinates (rear axle on the ground, x forward, y left, z up); ``translation`` is the camera position in the car."""

    image_size_px: tuple[int, int]  # width, height
    focal_px: tuple[float, float]  # fx, fy
    principal_px: tuple[float, float]  # cx, cy
    rotation: np.ndarray  # 3x3, camera -> car
    translation: np.ndarray  # 3, camera position in car coordinates
    model: str = "pinhole"
    cut_angle_rad: float = 0.0  # deformed_cylinder only


@dataclass(frozen=True)
class Calibration:
    lidar_origin_m: tuple[float, float, float] | None = None  # None: not known
    cameras: Mapping[str, CameraCalibration] = field(default_factory=dict)  # by camera name; empty: not known (added later, optional)


@dataclass(frozen=True)
class EgoState:
    speed_m_s: float
    accel_m_s2: float  # longitudinal
    yaw_rate_deg_s: float
    rotation: np.ndarray  # 3x3, car -> world
    translation: np.ndarray  # 3, car -> world


@dataclass(frozen=True)
class FrameInfo:
    index: int
    frame_time_ns: int
    labelled: bool
    offsets_ms: Mapping[str, float | None]  # per sensor in SENSORS: sample time minus frame time; None = no sample
    ego: EgoState | None
    n_points: Mapping[str, int | None]  # "radar", "lidar": points in the sample, None = no sample


@dataclass(frozen=True)
class SceneSecond:
    """One row of a scene stream (about one per second), allowed fields only: never a position, street, city or place.
    ``time_ns`` is on the clock of the stream (see ``SceneSeconds.same_clock``). ``None`` = the stream gives no value."""

    time_ns: int
    on_highway: bool | None = None
    on_ramp: bool | None = None
    in_tunnel: bool | None = None
    at_intersection: bool | None = None
    on_roundabout: bool | None = None
    road_type: str | None = None
    ego_speed: float | None = None  # any unit: only used to find the clock shift (correlation), never as a fact


@dataclass(frozen=True)
class SceneSeconds:
    """The facts per second of one recording. ``same_clock``: the times are on the clock of the frames; False: another clock
    (for example Unix against TAI), so the fact compares the ego speed to find the shift. ``problem``: the stream was there
    but could not be read (the rows are then empty)."""

    seconds: tuple[SceneSecond, ...] = ()
    same_clock: bool = True
    problem: str = ""


@dataclass(frozen=True)
class LabelBox:
    kind: str  # object, ignore
    label_class: str | None
    source_class: str | None
    instance_id: str  # always set (readers number boxes that have no id)
    track_id: int | str | None
    center: tuple[float, float, float]
    size: tuple[float, float, float]  # length, width, height
    yaw_rad: float
    velocity: tuple[float, float] | None = None
    occlusion: float | None = None
    truncation: float | None = None
    brake_light: str | None = None
    turn_left: str | None = None
    turn_right: str | None = None


@dataclass(frozen=True)
class PointSet:
    columns: Mapping[str, np.ndarray]  # float64 arrays, canonical names

    @property
    def n(self) -> int:
        return len(next(iter(self.columns.values()))) if self.columns else 0


PointSource = Callable[[int, str], PointSet | None]
# Camera name -> per frame the image time minus the frame time in ms (None: no image within the window); None: not known
CameraOffsets = Callable[[], Mapping[str, Sequence[float | None]] | None]


@dataclass
class RecordingData:
    """Everything a fact function may use for one recording. Points are loaded only when asked for."""

    info: RecordingInfo
    metadata: RecordingMetadata
    calibration: Calibration
    frames: list[FrameInfo]
    labels: list[list[LabelBox]]  # per frame
    _points: PointSource
    dataset: DatasetInfo = field(default_factory=lambda: DatasetInfo("", "", "", "", ()))
    camera_offsets: CameraOffsets = field(default=lambda: None)  # read only when a fact asks for it
    scene: SceneSeconds | None = None  # facts per second, when the reader has them (None: the dataset has no such stream)

    @property
    def recording_key(self) -> str:
        return self.info.recording_key

    def points(self, frame_index: int, sensor: str) -> PointSet | None:
        """Points of one sensor, or None when the sensor has no sample for this frame."""
        return self._points(frame_index, sensor)

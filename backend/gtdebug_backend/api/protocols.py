"""Extension Protocols of the workbench (decision 0013, PRODUCT_ARCHITECTURE §4.2).

Added card by card, each with the seam that uses it and a contract check in ``api.testing``; a Protocol is not added
before something implements and consumes it.

- ``Warmer`` (card P1.2): a background frame warmer the kernel throttles under memory pressure and yields to while
  foreground requests run. Implemented today by ``sensors.warm`` (module-level functions satisfy it).
- ``SceneSource`` (card S4.1): the original sensor data of one frame (camera images, point clouds, calibration), read on
  demand from a dataset the workbench does not own. Implemented by an integration (data module ``scene_source``).
- ``RecordingSource`` (card S4.1): a ``SceneSource`` that also knows its recordings, labels and ego motion, so that the dataset can be
  opened as a read-only run (``store_virtual.VirtualRun``) without writing a bundle.
- ``RunProvider`` (card S4.1): runs that are not folders with a manifest. The store lists them after the bundles.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Warmer(Protocol):
    def set_pressure(self, depth_cap: int | None = None, paused: bool = False) -> None:
        """Limit the warm-ahead depth (None = configured depth) or pause warming entirely. Must not block."""
        ...

    def foreground_count(self) -> int:
        """Foreground requests in flight right now; the kernel's background work waits while this is > 0."""
        ...


@dataclass(frozen=True)
class SceneCamera:
    """Calibration of one camera for one frame, in the shape of a frame's ``cameras`` entry of a run (schemas/README.md):
    ``intrinsics`` {fu, fv, u0, v0, ...}, ``R`` camera -> vehicle (3 x 3, columns x right, y down, z forward), ``t`` camera
    position in the vehicle frame (m). ``offset_ms`` = time of the image sample minus the frame time (None: not known)."""
    id: str
    image_size: tuple[int, int]
    model: str
    intrinsics: Mapping[str, float]
    R: Sequence[Sequence[float]]
    t: Sequence[float]
    offset_ms: float | None = None


@dataclass(frozen=True)
class ScenePoints:
    """One sensor's points of one frame in the vehicle frame (m). ``columns``: field name -> one float per point (all the
    same length; ``array.array`` or numpy), including ``x``, ``y``, ``z``. ``total`` = points in the sample before any
    cut the source applies (``cut``: how many were dropped, e.g. outside the range the model loads). ``offset_ms`` as in
    :class:`SceneCamera`."""
    sensor: str
    kind: str
    columns: Mapping[str, Sequence[float]]
    units: Mapping[str, str] = field(default_factory=dict)
    total: int = 0
    cut: int = 0
    offset_ms: float | None = None


@runtime_checkable
class SceneSource(Protocol):
    """Original data of one frame, addressed by ``(recording_key, frame_time_ns)`` only (never by a path). Read-only and
    lazy: nothing is read before it is asked for and nothing is written. Each sensor sample is the one nearest to the
    frame time within the source's own link window. Unknown recording or frame, or a missing sample: ``NotFound``
    (``api.errors``) with a plain message; a source that cannot read its folder raises ``ValueError`` when it is created.
    Safe to call from several threads."""

    def problems(self) -> list[str]:
        """Plain sentences about what is wrong with the source as a whole (empty = fine). Cheap."""
        ...

    def point_sensors(self) -> tuple[str, ...]:
        """Names for ``points`` (e.g. ``("lidar", "radar")``)."""
        ...

    def cameras(self, recording_key: str, frame_time_ns: int) -> list[str]:
        """Camera ids that have an image for this frame."""
        ...

    def calibration(self, recording_key: str, frame_time_ns: int) -> list[SceneCamera]:
        """Calibration of the cameras of :meth:`cameras`, in that order."""
        ...

    def image(self, recording_key: str, frame_time_ns: int, camera: str) -> bytes:
        """The stored image of one camera (JPEG bytes, not re-encoded)."""
        ...

    def points(self, recording_key: str, frame_time_ns: int, sensor: str) -> ScenePoints | None:
        """Decoded points of one sensor, or None when the frame has no sample of it."""
        ...


@dataclass(frozen=True)
class SceneRecording:
    """One recording of a dataset. ``key`` is the key ``SceneSource`` takes (a content hash, the same one a fact store uses);
    ``title`` a short neutral text for a menu (never the original file or recording name)."""
    key: str
    frame_times_ns: tuple[int, ...]
    title: str = ""


@runtime_checkable
class RecordingSource(SceneSource, Protocol):
    """The parts of a run bundle (schemas/README.md) that are not images and points, made on demand from the original data."""

    def version(self) -> str:
        """Changes when the data on disk changes (new or corrected recordings). Cheap: asked every few seconds."""
        ...

    def recordings(self) -> list[SceneRecording]:
        """Every recording with the times of its frames, in a stable order."""
        ...

    def model(self) -> dict[str, Any]:
        """The ``model`` entry of a manifest: ``classes``, ``bev_range``, ``cameras``, and ``sensors`` with their ``fields`` in the
        order the point tensors use. No model is behind it."""
        ...

    def frame(self, recording_key: str, frame_time_ns: int) -> dict[str, Any]:
        """The frame JSON without ``seq_id``, ``index``, ``timestamp_ns`` and ``tensors``: ``gt`` (every label, with
        ``source_track_id``), ``cameras`` (calibration; ``image`` None when there is no sample) and the ego fields."""
        ...


@runtime_checkable
class RunProvider(Protocol):
    """Offered by a plugin as its data module ``runs``. Both functions are cheap once the source is open and safe for threads."""

    def run_keys(self) -> list[str]:
        """Keys of the runs on offer now (empty when the feature is off). Never raises, never opens the data."""
        ...

    def get(self, run_key: str) -> Any | None:
        """The run (a ``store.Run``), or None when the key is not one of this provider. ``StoreError`` when it cannot be opened."""
        ...


__all__ = ["RecordingSource", "RunProvider", "SceneCamera", "ScenePoints", "SceneRecording", "SceneSource", "Warmer"]

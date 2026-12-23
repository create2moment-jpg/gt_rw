"""Ports: the small interfaces between the core and the outside (data formats, storage)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from sensor_state.core.model import (
    Calibration,
    DatasetInfo,
    FrameInfo,
    LabelBox,
    PointSet,
    RecordingInfo,
    RecordingMetadata,
)
from sensor_state.core.spec import Columns, FactSpec


class DatasetReader(Protocol):
    """Reads one dataset. Must return everything it has: labels are never filtered, no personal data is returned.
    A sensor without a sample for a frame is ``None`` (``points``) or has no offset (``FrameInfo``)."""

    def describe(self) -> DatasetInfo: ...

    def recordings(self) -> list[RecordingInfo]: ...

    def metadata(self, recording_key: str) -> RecordingMetadata: ...

    def frames(self, recording_key: str) -> list[FrameInfo]: ...

    def labels(self, recording_key: str, frame_index: int) -> list[LabelBox]: ...

    def points(self, recording_key: str, frame_index: int, sensor: str) -> PointSet | None: ...

    def calibration(self, recording_key: str) -> Calibration: ...

    def fingerprint(self, recording_key: str) -> str:
        """Identifies the content of the recording as this reader sees it: when it changes, the facts are computed again."""

    # Optional: ``content_fingerprint(recording_key) -> str``: all that the facts read of this recording (labels, points, odometry, calibration,
    # image times, scene, metadata) and nothing else (no creation dates, no paths): the same in every version of the dataset that has the same
    # recording. Needed for ``ReaderSpec.place_params`` and ``version_params``; without it ``fingerprint`` is used.

    # Optional: ``scene_seconds(recording_key) -> SceneSeconds | None``: the facts per second of the scene (allowed fields only,
    # never a position, street or city); None when the dataset has no such stream. Used by the fact group ``frame_scene``.

    # Optional: ``camera_offsets(recording_key) -> Mapping[str, Sequence[float | None]] | None``: for every camera whose image times are
    # known, one value per frame: image time minus frame time in ms, None = no image within the window. Used by ``frame_camera``.

    # Optional: ``data_issues(recording_key) -> list[tuple[str, str]]`` (code, plain text) for labels or samples the
    # reader had to leave out or change. The build reports them as problems; it is called after the labels were read.


class ObjectStore(Protocol):
    """The stored objects: one fact group of one recording each, written once, named by their fingerprint (DR-01)."""

    def object_info(self, fingerprint: str) -> Mapping[str, Any] | None:
        """The finished object (file, rows, sha256, unknown share per column), or None when it is not there."""

    def prepare(self, spec: FactSpec, columns: Columns) -> Any:
        """Check and convert the rows (wrong types raise here). Non-finite numbers become unknown."""

    def write(self, spec: FactSpec, fingerprint: str, recording_key: str, prepared: Any,
              extra: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        """Write the object: the data file first, then the small file that says it is finished. ``extra`` (JSON values) goes into
        that same small file, so it is there whenever the object counts as finished."""

    def amend(self, fingerprint: str, extra: Mapping[str, Any]) -> Mapping[str, Any]:
        """Add ``extra`` to the small file of a finished object (the data file and the keys of the small file stay)."""

    def load(self, fingerprint: str) -> Columns:
        """The rows of a finished object."""

    def old_names(self, note: str) -> Mapping[str, str]:
        """Name -> older name of the same object, as noted by ``note_old_names`` (empty when there is no note)."""

    def note_old_names(self, note: str, names: Mapping[str, str]) -> None:
        """Write the note ``note``. Losing one costs only computing again."""


class FactStore(ObjectStore, Protocol):
    """Objects plus the manifests and the catalog that make them visible."""

    def describe(self) -> Mapping[str, Any]:
        """Redacted location, table format and its options, as written to the manifest."""

    def catalog_has(self, kind: str, unit_id: str) -> bool: ...

    def commit(self, kind: str, unit_id: str, manifest: Mapping[str, Any], summary: Mapping[str, Any]) -> None:
        """Write the manifest of the unit, then its catalog entry (nothing is visible before that)."""


__all__ = ["DatasetReader", "FactStore", "Mapping", "ObjectStore"]

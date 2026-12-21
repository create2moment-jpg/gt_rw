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

    # Optional: ``data_issues(recording_key) -> list[tuple[str, str]]`` (code, plain text) for labels or samples the
    # reader had to leave out or change. The build reports them as problems; it is called after the labels were read.


class BuildSession(Protocol):
    """One build into a temporary place. Nothing is visible as a finished store before ``commit``."""

    build_id: str
    notes: list[tuple[str, str]]  # (code, text) of things to report, e.g. a lock that was taken over

    def reuse(self, group: str) -> str:
        """Take the group's table unchanged from the previous store; returns its path for the manifest.
        A versioned store points to the earlier file, a swapped store copies it."""

    def open(self, spec: FactSpec) -> None:
        """Create the group's table (also when no row follows)."""

    def prepare(self, spec: FactSpec, columns: Columns) -> Any:
        """Check and convert the rows of one recording (wrong types raise here). Non-finite numbers become unknown."""

    def append(self, spec: FactSpec, recording_key: str, prepared: Any) -> None:
        """Add the prepared rows of one recording to the group's table."""

    def read_previous(self, group: str, recording_key: str) -> Columns | None:
        """Rows of one recording from the previous store, or None when it has none."""

    def commit(self, manifest: Mapping[str, Any]) -> None:
        """Make the build final: the manifest is written last."""

    def abort(self) -> None: ...

    def stats(self) -> Mapping[str, Mapping[str, Any]]:
        """Per written group: path, rows, sha256 (after close), share of unknown per column."""


class FactStore(Protocol):
    def previous_manifest(self) -> Mapping[str, Any] | None:
        """The manifest of a finished store, None if there is none. Raises VersionMismatch if it cannot be read."""

    def group_file_ok(self, group: str, entry: Mapping[str, Any]) -> bool:
        """The group's file exists and has the size/hash noted in the manifest entry."""

    def begin(self) -> BuildSession: ...

    def describe(self) -> Mapping[str, Any]:
        """Redacted location, commit strategy, table format and its options, as written to the manifest."""


__all__ = ["BuildSession", "DatasetReader", "FactStore", "Mapping"]

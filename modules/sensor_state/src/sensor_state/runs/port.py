"""The prediction reader port (IF-03): one reader per format of saved predictions. Like a dataset reader it returns
reader-neutral records; it never returns recording names or personal data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from sensor_state.core.spec import NoParams
from sensor_state.runs.model import PredictionBoxes, PredictionFrames, SourceInfo


class PredictionReader(Protocol):
    def describe(self) -> SourceInfo:
        """Run entry: name, version, settings and every limit the source knows (unknown ones stay unknown)."""

    def recordings(self) -> list[str]:
        """Recording keys (``split_hash``) of the recordings in the source, in a fixed order."""

    def fingerprint(self, recording_key: str) -> str:
        """Identifies the content of the recording as this reader returns it."""

    def frames(self, recording_key: str) -> PredictionFrames:
        """Every evaluated frame, also those without a box."""

    def boxes(self, recording_key: str) -> PredictionBoxes:
        """Every box of the recording; the class is already the module's class."""

    # Optional: ``issues() -> list[tuple[str, str]]`` (code, plain text) for rows or recordings the reader had to leave
    # out or change; the command reports them as problems. Called after all recordings were read.


@dataclass(frozen=True)
class PredictionReaderSpec:
    """``factory(data, params)`` returns an object that satisfies :class:`PredictionReader`."""

    name: str
    version: str
    description: str
    factory: Callable[[str, Any], Any]
    params: type = NoParams
    plugin_api: tuple[int, int] = (1, 1)

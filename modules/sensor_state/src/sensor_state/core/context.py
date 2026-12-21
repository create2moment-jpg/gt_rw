"""What a fact sees (DR-05): the recording, its settings, the rows it needs lined up by key, and a way to report."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sensor_state.core.errors import Problem
from sensor_state.core.model import RecordingData


class Context:
    """``recording``: the data (points only of the sensors the fact declares). ``params``: the fact's settings.
    ``keys``: the key values of the level in order (the rows the fact must give), or None for a level without spine.
    ``input(name)``: the columns of a needed group, one row per key, in the order of ``keys``."""

    def __init__(self, recording: RecordingData, params: Any, keys: list[Any] | None,
                 load: Callable[[str], dict[str, list[Any]]], where: str) -> None:
        self.recording = recording
        self.params = params
        self.keys = keys
        self._load = load
        self._where = where
        self._inputs: dict[str, dict[str, list[Any]]] = {}
        self.problems: list[Problem] = []

    def input(self, name: str) -> dict[str, list[Any]]:
        if name not in self._inputs:
            self._inputs[name] = self._load(name)
        return self._inputs[name]

    def problem(self, code: str, text: str) -> None:
        """Report something about the data that does not stop the build (it is listed as a problem)."""
        self.problems.append(Problem(code, self._where, text))

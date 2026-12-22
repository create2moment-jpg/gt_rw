"""The original data behind the sensor state: the integration's source, opened once.

Nothing here knows a dataset format. An integration offers ``make_source(dataset_folder, split)`` as its data module ``scene_source``
(``plugins.registry().data_module``); without it, or without the folder, the facts still work and the reason is shown.
"""
from __future__ import annotations

import threading
from typing import Any

from ..api.protocols import SceneSource
from ..guard.singleflight import SingleFlight

FLIGHTS = SingleFlight(timeout_s=120.0)


class NoSource(Exception):
    """The original data cannot be read; ``str(e)`` is the plain sentence for the user, with what to set."""


def provider() -> Any | None:
    """The data module ``scene_source`` of an integration, or None."""
    from ..plugins import registry
    return registry().data_module("scene_source")


class SourceHolder:
    """One opened source per (dataset folder, split); a failure is not kept (the next request tries again)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, str] | None = None
        self._source: SceneSource | None = None

    def get(self, folder: str, split: str) -> SceneSource:
        mod = provider()
        if mod is None or not hasattr(mod, "make_source"):
            raise NoSource("no integration offers the original data of a dataset. Enable the integration on the Solution page.")
        if not folder.strip():
            raise NoSource("the original dataset folder is not set: enter it in the Sensor state settings of the player")
        key = (folder, split)
        with self._lock:
            if self._key == key and self._source is not None:
                return self._source

        def open_it() -> SceneSource:
            try:
                src = mod.make_source(folder, split)
                bad = src.problems()          # also loads the recording list once, here and not inside a request lock
            except (ValueError, OSError) as e:
                raise NoSource(str(e)[:300] or "the dataset folder cannot be read; check it in the Sensor state settings of the player") from e
            if bad:
                raise NoSource(bad[0][:300] + " (check the dataset folder and split in the Sensor state settings of the player)")
            with self._lock:
                self._key, self._source = key, src
            return src

        return FLIGHTS.do(("open", *key), open_it)

    def drop(self) -> None:
        with self._lock:
            self._key, self._source = None, None

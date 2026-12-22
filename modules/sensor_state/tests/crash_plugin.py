"""Test plug-in: a reader `crashy` (scale scenes) whose recordings can kill their worker or hang, chosen by environment
variables, so that the worker handling of a build can be tested (loaded in the worker processes by name)."""

from __future__ import annotations

import os
import time
from pathlib import Path

from sensor_state.core.spec import NoParams, ReaderSpec
from sensor_state.readers.synthetic import ScaleReader

PLUGIN_API = (1, 1)


def _indices(name: str) -> set[int]:
    return {int(x) for x in os.environ.get(name, "").split(",") if x}


class CrashyReader(ScaleReader):
    def labels(self, recording_key, frame_index):
        i = self._index[recording_key]
        if i in _indices("SS_TEST_DIE"):
            os._exit(7)
        if i in _indices("SS_TEST_HANG"):
            time.sleep(3600)
        if i in _indices("SS_TEST_DIE_ONCE"):
            marker = Path(os.environ["SS_TEST_MARKER"]) / f"died-{i}"
            if not marker.exists():
                marker.write_text("x", encoding="ascii")
                os._exit(7)
        return super().labels(recording_key, frame_index)


READER = ReaderSpec(name="crashy", version="1", description="test reader that can kill its worker",
                    factory=lambda data, params, link: CrashyReader(*[int(x) for x in data.split(":")]), params=NoParams)

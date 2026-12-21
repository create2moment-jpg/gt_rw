"""Changes to the built model that make a run a what-if (``api.Intervention``): radar scans per sensor, radar point filter."""

from __future__ import annotations

from typing import Any

from . import radar_frames as RF
from . import radar_point_filter as RPF


class RadarFrames:
    """Radar scans per sensor (decision 0008). With ``k`` None it only reads the model's value for the record."""

    id = "radar_frames"

    def __init__(self, k: int | None) -> None:
        self.k = k
        self._record: dict = {}
        self._restore: list[tuple[Any, Any]] = []

    def install(self, model: Any) -> None:
        self._record = RF.apply(model, self.k)   # raises before it changes anything
        if self.k is not None:
            self._restore = [(m, self._record["model_default"]) for _, m in RF.find(model)]

    def record(self) -> dict:
        return dict(self._record)

    def uninstall(self) -> None:
        for m, old in self._restore:
            setattr(m, RF.ATTR, old)
        self._restore = []


class RadarPointFilter:
    """Drops radar points before the model (decision 0012, experimental)."""

    id = "radar_point_filter"

    def __init__(self, spec: str) -> None:
        self.filter = RPF.PointFilter(RPF.parse(spec), RPF.column_map())

    def install(self, model: Any) -> None:
        self.filter.install(RF.find(model))

    def record(self) -> dict:
        return self.filter.record()

    def uninstall(self) -> None:
        self.filter.close()

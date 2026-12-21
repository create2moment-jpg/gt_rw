"""What an integration declares about the data sources and frames it writes (``source_kinds`` data module).

The kernel never names a data supplier. An integration offers these optional names in its ``source_kinds`` module
(``[provides.data]`` of its ``plugin.toml``); with none installed every value is neutral and the dependent checks idle:

    SENSOR_TIMING_KEY       frame key whose object holds ``stream_dt_ms`` (sensor stream -> offset to the frame, ms),
                            ``radar_stream`` and ``datums`` (list of ``{rel: ...}`` files read for the frame)
    REGENERABLE_SOURCE_KINDS  source kinds of a bundle that can be rebuilt from its source, so a cache may evict it
    PREPROCESSED_EGO_KIND   source kind of runs whose ego motion is preprocessed (relative, possibly subsampled)

Read once per call (not per frame): ``props = source_props()``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceProps:
    sensor_timing_key: str = ""
    regenerable_kinds: frozenset[str] = frozenset()
    preprocessed_ego_kind: str = ""


def source_props() -> SourceProps:
    from . import registry  # late: the registry module imports the settings layer
    mod = registry().data_module("source_kinds")
    if mod is None:
        return SourceProps()
    return SourceProps(
        sensor_timing_key=str(getattr(mod, "SENSOR_TIMING_KEY", "") or ""),
        regenerable_kinds=frozenset(str(k) for k in getattr(mod, "REGENERABLE_SOURCE_KINDS", ()) or ()),
        preprocessed_ego_kind=str(getattr(mod, "PREPROCESSED_EGO_KIND", "") or ""))

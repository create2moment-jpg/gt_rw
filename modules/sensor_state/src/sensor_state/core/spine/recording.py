"""Fact group `recording`: one row per recording, with metadata (the value, `mixed`, or unknown)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sensor_state.core.common import col
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec

MIXED = "mixed"
# Words that must never be a metadata key (personal data); defence in depth behind the readers' allow-lists.
FORBIDDEN_KEY_WORDS = frozenset(
    {"lat", "lon", "lng", "latitude", "longitude", "vin", "name", "street", "city", "state", "gps", "file", "location"}
)


@dataclass(frozen=True)
class Params:
    unknown_tokens: list[str] = field(default_factory=lambda: ["NotSet"])  # stored as unknown


def _clean(values: Sequence[Any], unknown_tokens: Sequence[str]) -> list[Any]:
    return [v for v in values if v is not None and v not in unknown_tokens]


def summarise_text(values: Sequence[Any], unknown_tokens: Sequence[str]) -> str | None:
    """One value -> that value; several different values -> `mixed`; none -> unknown."""
    distinct = sorted({str(v) for v in _clean(values, unknown_tokens)})
    if not distinct:
        return None
    return distinct[0] if len(distinct) == 1 else MIXED


def summarise_yes_no(values: Sequence[Any]) -> str | None:
    """Only real booleans (and the texts 'true' and 'false') count; any other value is unknown."""
    distinct = {v if isinstance(v, bool) else v.lower() == "true" for v in values
                if isinstance(v, bool) or (isinstance(v, str) and v.lower() in ("true", "false"))}
    if not distinct:
        return None
    return MIXED if len(distinct) > 1 else ("yes" if True in distinct else "no")


def summarise_int(values: Sequence[Any]) -> int | None:
    """One value -> that value; mixed or none -> unknown."""
    distinct = {int(v) for v in values if v is not None}
    return distinct.pop() if len(distinct) == 1 else None


def check_meta_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if set(str(k).lower().split("_")) & FORBIDDEN_KEY_WORDS:
                raise ValueError(f"metadata key '{path}{k}' looks like personal data and is refused")
            check_meta_keys(v, f"{path}{k}.")


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    f = data.metadata.fields
    tok = params.unknown_tokens
    check_meta_keys(data.metadata.extra)
    labelled = [fr.frame_time_ns for fr in data.frames if fr.labelled]
    times = [fr.frame_time_ns for fr in data.frames]
    row: dict[str, Any] = {
        "recording_key": data.recording_key,
        "start_ns": min(times) if times else None,
        "duration_s": (max(labelled) - min(labelled)) / 1e9 if labelled else None,
        "n_frames": len(labelled),
        "label_kind": data.info.label_kind,
        "radar_generation": data.info.radar_generation,
        "time_of_day": summarise_text(f.get("time_of_day", ()), tok),
        "precipitation": summarise_text(f.get("precipitation", ()), tok),
        "sky": summarise_text(f.get("sky", ()), tok),
        "atmosphere": summarise_text(f.get("atmosphere", ()), tok),
        "road_type": summarise_text(f.get("road_type", ()), tok),
        "speed_limit_kmh": summarise_int(f.get("speed_limit_kmh", ())),
        "is_tunnel": summarise_yes_no(f.get("is_tunnel", ())),
        "is_intersection": summarise_yes_no(f.get("is_intersection", ())),
        "is_roundabout": summarise_yes_no(f.get("is_roundabout", ())),
        "meta_json": json.dumps(dict(data.metadata.extra), sort_keys=True) if data.metadata.extra else None,
    }
    return {k: [v] for k, v in row.items()}


_META = "recording metadata, list of values over the recording"
_MIX = "value; `mixed` when it changes within the recording; unknown when the data has no value"

SPEC = FactSpec(
    name="recording",
    version=1,
    level="recording",
    spine=True,
    description="One row per recording: time, label kind, radar generation and metadata.",
    params=Params,
    compute=compute,
    columns=(
        col("recording_key", "text", "", "key (split hash)", "never empty", "dataset"),
        col("start_ns", "int", "ns", "first frame", "no frame", "frames"),
        col("duration_s", "real", "s", "labelled time", "no labelled frame", "frames"),
        col("n_frames", "int", "count", "labelled frames", "never empty", "frames"),
        col("label_kind", "text", "", "manual, auto", "dataset does not tell", "dataset"),
        col("radar_generation", "text", "", "gen5, gen7", "no radar stream", "dataset"),
        col("time_of_day", "text", "", _MIX, "no value or `NotSet`", _META),
        col("precipitation", "text", "", _MIX, "no value or `NotSet`", _META),
        col("sky", "text", "", _MIX, "no value or `NotSet`", _META),
        col("atmosphere", "text", "", _MIX, "no value or `NotSet`", _META),
        col("road_type", "text", "", _MIX, "no value or `NotSet`", _META),
        col("speed_limit_kmh", "int", "km/h", "speed limit", "no value or mixed", _META),
        col("is_tunnel", "text", "", "yes, no, mixed", "no value", _META),
        col("is_intersection", "text", "", "yes, no, mixed", "no value", _META),
        col("is_roundabout", "text", "", "yes, no, mixed", "no value", _META),
        col("meta_json", "text", "", "all other metadata except personal data", "no further metadata", _META, "C"),
    ),
)

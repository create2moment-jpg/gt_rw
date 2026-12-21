"""Helpers shared by the spine and the fact files (not a fact group itself)."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any

from sensor_state.core import keys
from sensor_state.core.context import Context
from sensor_state.core.errors import DuplicateKeyError
from sensor_state.core.model import LabelBox, RecordingData
from sensor_state.core.spec import Column, Columns, FactSpec

STATUS_OK = "ok"
STATUS_NO_SENSOR = "no_sensor"
STATUS_NO_TRACK = "no_track"
STATUS_NOT_COMPUTED = "not_computed"
STATUS_ERROR = "error"
STATUS_VALUES = ("ok", "no_sensor", "no_track", "out_of_path", "not_computed", "error")
STATUS_RULE = "never empty; says why other columns of the row are empty"


def col(name: str, type_: str, unit: str, meaning: str, unknown: str, source: str, trust: str = "A", **kw: Any) -> Column:
    return Column(name, type_, unit, meaning, unknown, source, trust, **kw)


def status_col(name: str, meaning: str) -> Column:
    return col(name, "text", "", meaning + " (ok, no_sensor, no_track, out_of_path, not_computed, error)", STATUS_RULE, "derived")


def object_key_col() -> Column:
    return col("object_key", "text", "", "key of the object (frame, kind, track or instance id)", "never empty", "derived")


def iter_objects(data: RecordingData) -> Iterator[tuple[int, LabelBox]]:
    """All labels in a fixed order: frame by frame, in the order the reader gives them. Every object-level group
    has one row per item, in this order."""
    for frame_index, boxes in enumerate(data.labels):
        for box in boxes:
            yield frame_index, box


def box_id(box: LabelBox) -> int | str:
    return box.track_id if box.track_id is not None else box.instance_id


def object_keys(data: RecordingData) -> list[str]:
    """Object key of every label; stops the build when two labels get the same key."""
    frame_keys = frame_key_list(data)
    out: list[str] = []
    seen: set[str] = set()
    for frame_index, box in iter_objects(data):
        key = keys.object_key(frame_keys[frame_index], data.dataset.label_set, box.kind, box_id(box))
        if key in seen:
            raise DuplicateKeyError(
                f"two labels have the same object key in recording {data.recording_key[:12]}, frame {frame_index} "
                f"({box.kind} {box_id(box)})"
            )
        seen.add(key)
        out.append(key)
    return out


def frame_key_list(data: RecordingData) -> list[str]:
    return [keys.frame_key(data.recording_key, data.dataset.frame_clock, f.frame_time_ns) for f in data.frames]


def aligned_keys(ctx: Context) -> list[str]:
    """The object keys of the level, in the order of the labels (the engine lines every group up to them)."""
    if ctx.keys is None:
        raise ValueError("this fact group has no rows of its level to line up with")
    return ctx.keys


def empty_columns(spec: FactSpec, n: int) -> Columns:
    return {c.name: [None] * n for c in spec.columns}


def not_computed(spec: FactSpec, ctx: Context, status_name: str) -> Columns:
    """Rows with empty values and status ``not_computed`` for a group whose calculation is not built yet."""
    ks = aligned_keys(ctx)
    cols = empty_columns(spec, len(ks))
    cols["object_key"] = list(ks)
    cols[status_name] = [STATUS_NOT_COMPUTED] * len(ks)
    return cols


def finite(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None


def wrap_deg(a: float) -> float:
    """Angle in degrees wrapped to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def mode(values: Sequence[Any]) -> Any:
    counts: dict[Any, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return max(counts, key=lambda k: (counts[k], str(k))) if counts else None

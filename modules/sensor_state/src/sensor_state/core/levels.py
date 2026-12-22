"""Levels of the tables (DR-07): a registry with the key column, the parts of the key and the parent level.
A new kind of fact (second, event, pair, lane) registers a level; nothing in the core changes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    name: str
    key: str  # the combined key column (128 bit)
    parts: tuple[str, ...] = ()  # the natural parts of the key; they are stored as columns too
    parent: str | None = None
    within: tuple[str, ...] = ()  # levels with several rows per ``key``: the columns that tell these rows apart (DR-34)

    @property
    def row_key(self) -> tuple[str, ...]:
        """The columns that name one row together: the key alone, or the key and ``within``."""
        return (self.key, *self.within)


_LEVELS: dict[str, Level] = {}


def register_level(level: Level) -> None:
    if level.parent is not None and level.parent not in _LEVELS:
        raise ValueError(f"level '{level.name}': unknown parent level '{level.parent}'")
    _LEVELS[level.name] = level


def unregister_level(name: str) -> None:
    _LEVELS.pop(name, None)


def get_level(name: str) -> Level:
    if name not in _LEVELS:
        raise ValueError(f"unknown level '{name}'; known levels: {', '.join(sorted(_LEVELS))}")
    return _LEVELS[name]


def levels() -> dict[str, Level]:
    return dict(_LEVELS)


register_level(Level("recording", "recording_key"))
register_level(Level("frame", "frame_key", ("recording_key", "frame_clock", "frame_time_ns"), "recording"))
register_level(Level("object", "object_key", ("frame_key", "label_set", "kind", "track_id"), "frame"))
register_level(Level("track", "track_key", ("recording_key", "label_set", "track_id"), "recording"))
# What one sensor adds to an object (DR-34): ``key`` is the key of the object, so there are 0 to many rows per object and no hash per row.
register_level(Level("camera_part", "object_key", ("object_key", "camera"), "object", within=("camera",)))
register_level(Level("radar_point", "object_key", ("object_key", "point"), "object", within=("point",)))
# What one sensor delivered in a frame, wherever it looked (DR-34).
register_level(Level("radar_frame", "frame_key", ("frame_key", "radar_id"), "frame", within=("radar_id",)))
register_level(Level("camera_frame", "frame_key", ("frame_key", "camera"), "frame", within=("camera",)))

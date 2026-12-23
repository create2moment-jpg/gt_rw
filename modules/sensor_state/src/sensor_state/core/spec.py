"""Declarative specs: a fact group and a reader are plain data plus one function."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from sensor_state.core.context import Context

Columns = dict[str, list[Any]]  # column name -> values, None = unknown
TYPES = ("text", "int", "real", "bool")
SCOPES = ("recording", "dataset", "run")  # only "recording" is built now
TRUST = ("A", "B", "C")  # A: from labels or sensors as they are, B: derived, C: experimental


@dataclass(frozen=True)
class Column:
    name: str
    type: str  # text, int, real, bool
    unit: str  # "" when there is none
    meaning: str
    unknown_rule: str  # when the value is empty
    source: str  # where it comes from (label, odometry, radar, lidar, derived, ...)
    trust: str = "A"
    computed: bool = True  # False: written empty, the calculation is not built yet


@dataclass(frozen=True)
class NoParams:
    """Parameters of a fact group without any."""


@dataclass(frozen=True)
class FactSpec:
    """One fact group = one table. ``compute(ctx)`` returns the columns for one recording (lists, numpy or Arrow
    arrays); the engine lines the rows up by ``key`` with the rows of the level."""

    name: str
    version: int
    level: str
    description: str
    columns: tuple[Column, ...]
    compute: Callable[[Context], Mapping[str, Any]]
    needs: tuple[str, ...] = ()  # other fact groups whose rows this one reads
    params: type = NoParams
    sensors: tuple[str, ...] = ()  # sensors whose points this group reads; the engine allows no others
    scope: str = "recording"  # recording: one recording in, rows out. dataset and run are declared, not built yet
    key: str = ""  # the key column; empty: the key of the level
    spine: bool = False  # the rows of the level itself (made by the core, never by a fact)
    plugin_api: tuple[int, int] = (1, 1)  # range of the plug-in API this spec was written for
    same_params: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # other group -> parameters that must have the same value there

    @property
    def key_column(self) -> str:
        return self.key or self.columns[0].name

    def column(self, name: str) -> Column:
        return next(c for c in self.columns if c.name == name)


@dataclass(frozen=True)
class LinkConfig:
    """How samples of different sensors are linked to a frame."""

    max_offset_ms: float = 50.0


@dataclass(frozen=True)
class ReaderSpec:
    """A dataset reader: ``factory(data, params, link)`` returns an object that satisfies ports.DatasetReader."""

    name: str
    version: str
    description: str
    factory: Callable[[str, Any, LinkConfig], Any]
    params: type = NoParams
    plugin_api: tuple[int, int] = (1, 1)
    meta: Mapping[str, str] = field(default_factory=dict)
    # Settings that change no fact, so they are not part of the name of a result (core/names.py). Only for a reader whose
    # ``content_fingerprint`` covers everything the facts read.
    place_params: tuple[str, ...] = ()  # where the data is, or what it is called
    version_params: tuple[str, ...] = ()  # which version or part of the data is read

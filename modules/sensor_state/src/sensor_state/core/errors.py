"""Problems, results and the exceptions that stop a build."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

EXIT_OK = 0
EXIT_PROBLEMS = 1
EXIT_USAGE = 2
EXIT_VERSION = 3
EXIT_STOPPED = 4


@dataclass(frozen=True)
class Problem:
    """One reported problem: a stable code, where it happened and a plain sentence (never personal data)."""

    code: str
    where: str
    text: str

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "where": self.where, "text": self.text}


@dataclass
class Result:
    """What every command returns; the command line prints exactly this as JSON."""

    command: str
    exit_code: int = EXIT_OK
    result: dict[str, Any] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.exit_code == EXIT_OK


class SensorStateError(Exception):
    """Base of the errors that map to an exit code."""

    exit_code = EXIT_USAGE
    code = "ERROR"
    details: Mapping[str, Any] = {}  # what a program needs for the next step; the ``result`` of the failed command


class UsageError(SensorStateError):
    """Wrong use or input; nothing was written."""

    code = "USAGE"


class RangesDiffer(UsageError):
    """Two runs were matched within different evaluation ranges, so they cannot be compared yet. ``details``: {``range``, ``range_text``, ``ranges``: the two as they
    are, in words, ``match``: which match sets to make first, each with its ``command``}."""

    code = "RANGES_DIFFER"

    def __init__(self, text: str, details: Mapping[str, Any]) -> None:
        super().__init__(text)
        self.details = details


class AreasDiffer(UsageError):
    """One of two runs was matched before ignore areas were left out, so they cannot be compared yet. ``details``: ``match``, the match sets to make again."""

    code = "AREAS_DIFFER"

    def __init__(self, text: str, details: Mapping[str, Any]) -> None:
        super().__init__(text)
        self.details = details


class BudgetMismatch(SensorStateError):
    """The error budget counts other hits, misses or false boxes than ``metrics`` for the same question: a fault of the program, so no table is given.
    ``details``: ``differs``, one entry per place with both counts."""

    exit_code = EXIT_PROBLEMS
    code = "BUDGET_MISMATCH"

    def __init__(self, text: str, details: Mapping[str, Any]) -> None:
        super().__init__(text)
        self.details = details


class DuplicateKeyError(SensorStateError):
    """A key that must be unique is not. The build stops, nothing is written."""

    code = "DUPLICATE_KEY"


class PlanError(SensorStateError):
    """Unknown fact group, unknown need or a cycle between fact groups."""

    code = "PLAN"


class VersionMismatch(SensorStateError):
    """The store was written with a schema version this program cannot read; nothing changed."""

    exit_code = EXIT_VERSION
    code = "VERSION"

"""The stored input: one line per split that is expected, and one line per split and check that was measured.

Everything is checked when it is made, so an object that exists is valid. Wrong input raises ``InputError``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

Usage = Literal["train", "val"]
LabelKind = Literal["manual", "auto"]
Status = Literal["ok", "not_applicable", "not_measurable", "failed"]
SCHEMAS = {name: 1 for name in ("expected", "measurement", "policy", "decision", "report", "verify")}
UNKNOWN = "unknown"


class InputError(ValueError):
    """Wrong input. The text says what is wrong and, where it helps, what to do."""


def schema(name: str) -> str:
    return f"split_quality.{name}/{SCHEMAS[name]}"


def check_schema(found: object, name: str) -> None:
    if found == schema(name):
        return
    start, _, number = str(found).rpartition("/")
    if start == f"split_quality.{name}" and number.isdigit() and int(number) > SCHEMAS[name]:
        raise InputError(f"written by a newer split_quality ({found}); update this one")
    raise InputError(f"schema is {found!r}, expected {schema(name)!r}")


def canonical(doc: Any) -> str:
    """One JSON line that is the same for the same content."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def digest(parts: Iterable[str]) -> str:
    """sha256 over lines of text."""
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode() + b"\n")
    return h.hexdigest()


def require(ok: bool, text: str) -> None:
    if not ok:
        raise InputError(text)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\n" not in value


def _check_split(split_id: object, usage: object, label_kind: object) -> None:
    require(isinstance(split_id, str) and bool(split_id) and not any(c.isspace() for c in split_id), "split_id must be a text without spaces")
    require(usage in get_args(Usage), f"usage is {usage!r}, allowed are train and val; test splits are never judged")
    require(label_kind is None or label_kind in get_args(LabelKind), f"label_kind is {label_kind!r}, allowed are manual, auto and null")


class Count(NamedTuple):
    """``fired`` of ``checked`` cases broke a rule."""

    checked: int
    fired: int


@dataclass(frozen=True, slots=True)
class Source:
    """The dataset version and the label stream that were measured."""

    dataset: str
    version: int
    label_stream: str

    def __post_init__(self) -> None:
        require(_is_text(self.dataset) and _is_text(self.label_stream), "source needs the names of the dataset and of the label stream")
        require(type(self.version) is int and self.version >= 1, "source needs the number of the dataset version; 0 (newest) can change and is refused")


@dataclass(frozen=True, slots=True)
class Expected:
    """One split of the dataset version, measured or not. ``groups``: group -> the values seen in the split, e.g.
    ``{"time_of_day": ("day", "dusk")}``; empty or missing = not known. Kept sorted and without repeats."""

    split_id: str
    usage: Usage
    label_kind: LabelKind | None
    source: Source
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_split(self.split_id, self.usage, self.label_kind)
        require("label_kind" not in self.groups, "label_kind is a field of its own, not one of the groups")
        require(all(_is_text(k) and isinstance(v, tuple) and all(map(_is_text, v)) for k, v in self.groups.items()), "groups must map a name to a list of texts")
        object.__setattr__(self, "groups", {k: tuple(sorted(set(v))) for k, v in self.groups.items()})

    def values(self, group: str) -> tuple[str, ...]:
        """The values of a group without repeats, or ``("unknown",)``."""
        found = (self.label_kind or "",) if group == "label_kind" else self.groups.get(group, ())
        return tuple(sorted({v for v in found if v and v.lower() != UNKNOWN})) or (UNKNOWN,)


@dataclass(frozen=True, slots=True)
class Measurement:
    """What one check found in one split. ``why`` is a short reason without names or paths; it is shown in the report."""

    split_id: str
    usage: Usage
    label_kind: LabelKind | None
    check: str
    check_version: int
    rules_sha256: str
    status: Status
    source: Source
    counts: Mapping[str, Count] = field(default_factory=dict)
    why: str | None = None

    def __post_init__(self) -> None:
        _check_split(self.split_id, self.usage, self.label_kind)
        require(_is_text(self.check) and type(self.check_version) is int and self.check_version >= 1, "check needs a name and a version of at least 1")
        require(_is_text(self.rules_sha256), "rules_sha256 is missing: which rules made this record?")
        require(self.status in get_args(Status), f"status is {self.status!r}, allowed are {', '.join(get_args(Status))}")
        if self.status == "ok":
            require(bool(self.counts) and self.why is None, "status ok needs counts and no reason")
        else:
            require(not self.counts and _is_text(self.why), f"status {self.status} needs a reason and no counts")
        for name, (checked, fired) in self.counts.items():
            require(type(checked) is int and type(fired) is int and 0 <= fired <= checked, f"count {name!r} needs whole numbers with 0 <= fired <= checked")


def to_line(item: Expected | Measurement) -> str:
    doc = asdict(item)
    if isinstance(item, Measurement):
        doc["counts"] = {name: c._asdict() for name, c in item.counts.items()}
    return canonical({"schema": schema("expected" if isinstance(item, Expected) else "measurement"), **doc})


def _lines(path: Path, name: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """(place for an error text, content) of every line."""
    try:
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                place = f"{path.name}, line {number}"
                try:
                    doc = json.loads(line)
                    require(isinstance(doc, dict), "not a JSON object")
                    check_schema(doc.pop("schema", None), name)
                except ValueError as e:
                    raise InputError(f"{place}: {e}") from e
                yield place, doc
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"cannot read {path.name}: {type(e).__name__}") from e


def _wrong(place: str, e: Exception) -> InputError:
    return InputError(f"{place}: {e}" if isinstance(e, InputError) else f"{place}: a field is missing, unknown or of the wrong type ({e})")


def read_population(path: Path) -> list[Expected]:
    out: list[Expected] = []
    sources: dict[Source, Source] = {}  # one object instead of one per line
    for place, doc in _lines(path, "expected"):
        try:
            source = Source(**doc.pop("source"))
            groups = {sys.intern(k): tuple(map(sys.intern, v)) if isinstance(v, list) else v for k, v in doc.pop("groups").items()}
            out.append(Expected(**doc, source=sources.setdefault(source, source), groups=groups))
        except (TypeError, KeyError, AttributeError, InputError) as e:
            raise _wrong(place, e) from e
    return out


def read_records(paths: Sequence[Path]) -> Iterator[Measurement]:
    """The records of all files, in any order."""
    sources: dict[Source, Source] = {}
    for path in paths:
        for place, doc in _lines(path, "measurement"):
            try:
                source = Source(**doc.pop("source"))
                counts = {sys.intern(k): Count(**v) for k, v in doc.pop("counts").items()}
                record = Measurement(**doc, source=sources.setdefault(source, source), counts=counts)
            except (TypeError, KeyError, AttributeError, InputError) as e:
                raise _wrong(place, e) from e
            yield record

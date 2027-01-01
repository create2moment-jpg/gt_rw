"""The policy file: limits that turn measurements into a decision. Changing it never measures anything again."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, get_args

from .records import InputError, LabelKind, check_schema, require

Mode = Literal["report", "select"]
Action = Literal["leave_out", "review"]
CannotJudge = Literal["keep", "leave_out"]


def _is_share(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1


@dataclass(frozen=True, slots=True)
class Rule:
    """Fires when more than ``max_share`` of the cases are faults. With fewer than ``min_checked`` cases it abstains.
    ``label_kind`` limits it to splits with this kind of labels."""

    check: str
    count: str
    max_share: float
    min_checked: int
    action: Action
    label_kind: LabelKind | None = None

    def __post_init__(self) -> None:
        require(isinstance(self.check, str) and isinstance(self.count, str), "a rule needs the names of a check and of a count")
        require(_is_share(self.max_share), "max_share must be between 0 and 1")
        require(type(self.min_checked) is int and self.min_checked >= 1, "min_checked must be a whole number of at least 1")
        require(self.action in get_args(Action), "action must be leave_out or review")
        require(self.label_kind in (None, *get_args(LabelKind)), "label_kind of a rule must be manual or auto")


@dataclass(frozen=True, slots=True)
class Protect:
    """No list when more than ``max_left_out`` of the splits with this value would go, or when the group is known for
    less than ``min_known`` of all splits."""

    group: str
    value: str
    max_left_out: float
    min_known: float

    def __post_init__(self) -> None:
        require(isinstance(self.group, str) and isinstance(self.value, str), "a protection needs a group and a value")
        require(_is_share(self.max_left_out) and _is_share(self.min_known), "max_left_out and min_known must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Policy:
    """``min_measured``: share of the train splits that must be measured before a list may be written."""

    name: str
    mode: Mode = "report"
    cannot_judge: CannotJudge = "keep"
    min_measured: float | None = None
    rules: tuple[Rule, ...] = ()
    protect: tuple[Protect, ...] = ()
    text: str = ""

    def __post_init__(self) -> None:
        require(isinstance(self.name, str) and bool(self.name), "the policy needs a name")
        require(self.mode in get_args(Mode), "mode must be report or select")
        require(self.cannot_judge in get_args(CannotJudge), "cannot_judge must be keep or leave_out")
        require(self.min_measured is None or (_is_share(self.min_measured) and self.min_measured > 0), "min_measured must be above 0 and at most 1")
        if self.mode == "select":
            require(self.min_measured is not None, "mode select needs min_measured")
            require(bool(self.rules), "mode select needs at least one rule")


def _table[T: Rule | Protect | Policy](kind: type[T], doc: Any, what: str) -> T:
    names = {f.name for f in fields(kind)}
    require(isinstance(doc, dict), f"{what} is not a table")
    require(set(doc) <= names, f"{what}: unknown setting {', '.join(sorted(set(doc) - names))}")
    try:
        return kind(**doc)
    except TypeError as e:
        raise InputError(f"{what}: {str(e).partition(') ')[2]}") from e


def parse_policy(text: str) -> Policy:
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise InputError(f"not a TOML file: {e}") from e
    check_schema(doc.pop("schema", None), "policy")
    wrong = {"text", "rules"} & set(doc)
    require(not wrong, f"unknown setting {', '.join(sorted(wrong))} (a rule starts with [[rule]])")
    if doc.get("mode") == "select":
        require("cannot_judge" in doc, "mode select needs cannot_judge: keep or leave_out")
    rules, protect = doc.pop("rule", []), doc.pop("protect", [])
    require(isinstance(rules, list) and isinstance(protect, list), "write [[rule]] and [[protect]] with two brackets")
    parts = {"rules": tuple(_table(Rule, r, f"rule {i}") for i, r in enumerate(rules, 1)),
             "protect": tuple(_table(Protect, p, f"protect {i}") for i, p in enumerate(protect, 1))}
    return _table(Policy, {**doc, **parts, "text": text}, "policy")


def load_policy(path: Path | None = None) -> Policy:
    """The policy of a file; without one the shipped ``report_only``, which leaves nothing out."""
    try:
        text = (path or files(__package__) / "policies" / "report_only.toml").read_text(encoding="utf-8-sig")
        return parse_policy(text)
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"cannot read the policy: {type(e).__name__}") from e
    except InputError as e:
        raise InputError(f"policy {path.name if path else 'report_only'}: {e}") from e

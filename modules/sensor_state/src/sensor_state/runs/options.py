"""``--option KEY=VALUE`` of a prediction reader: checked against the fields of the reader's parameter dataclass."""

from __future__ import annotations

import dataclasses
import difflib
import typing
from collections.abc import Sequence
from typing import Any

from sensor_state.core.errors import UsageError


def build_params(cls: type, options: Sequence[str]) -> Any:
    """An instance of ``cls`` from ``KEY=VALUE`` texts. A list field takes the key more than once."""
    hints = typing.get_type_hints(cls)
    if not dataclasses.is_dataclass(cls):
        if options:
            raise UsageError("this reader takes no options")
        return cls()
    values: dict[str, Any] = {}
    for text in options:
        key, sep, raw = text.partition("=")
        if not sep or not key:
            raise UsageError(f"option '{text}' is not KEY=VALUE")
        if key not in hints:
            hit = difflib.get_close_matches(key, list(hints), n=1)
            raise UsageError(f"unknown option '{key}'" + (f" (closest: '{hit[0]}')" if hit else "") + f"; options: {', '.join(hints) or 'none'}")
        hint = hints[key]
        if typing.get_origin(hint) is list:
            values.setdefault(key, []).append(raw)
            continue
        try:
            values[key] = {bool: lambda v: {"true": True, "false": False}[v.lower()], int: int, float: float, str: str}[hint](raw)
        except (KeyError, ValueError) as exc:
            raise UsageError(f"option '{key}': '{raw}' is not a valid {getattr(hint, '__name__', hint)}") from exc
    return cls(**values)

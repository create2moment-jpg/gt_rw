"""How the debug lines of a run look: a block has a title and one named value per line, a table has aligned columns. Text only, no import of the driver.

Example: ``block("PART 3 of 14", [("batch", "8", "batch_size_val")])``. A value that is not known is "?", never 0."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

WIDTH = 80
RULE = "-" * WIDTH


def head(title: str) -> str:
    return f"---- {title} ".ljust(WIDTH, "-")


def of(value: Any, unit: str = "") -> str:
    return "?" if value is None else f"{value} {unit}".rstrip()


def block(title: str, rows: Iterable[tuple[str, Any] | tuple[str, Any, str]], end: bool = False) -> list[str]:
    """``rows``: (name, value) or (name, value, remark). ``end``: a rule below it."""
    return [head(title), *(f"  {r[0]:<18}{r[1]!s:<11}{'  ' + r[2] if len(r) > 2 and r[2] else ''}".rstrip() for r in rows), *([RULE] if end else [])]


def table_row(cells: Sequence[Any], widths: Sequence[int]) -> str:
    """Numbers and words to the right; a width of 0 is the free text at the end."""
    return "  ".join(("?" if c is None else str(c)).rjust(w) for c, w in zip(cells, widths, strict=True)).rstrip()

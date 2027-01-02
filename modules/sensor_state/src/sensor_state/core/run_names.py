"""How the texts of an answer call its runs: A is the first one, then B, C and D (DR-53)."""

from __future__ import annotations

from collections.abc import Sequence

MAX_RUNS = 4  # of one `metrics` answer; raise it only after measuring the memory


def run_letter(index: int) -> str:
    return "ABCD"[index]


def listed(items: Sequence[str]) -> str:
    """'A', 'A and B', 'A, B and C'."""
    return " and ".join(x for x in (", ".join(items[:-1]), *items[-1:]) if x)

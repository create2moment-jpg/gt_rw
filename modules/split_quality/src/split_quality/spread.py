"""Do the faults pile up in a few splits, or is every split about equally good?

Rare faults pile up in some splits even when all splits are equally good. So the share of all faults that lies in the
worst splits is compared with the share expected by chance: fired ~ binomial(checked, common rate), ranked the same way.
The expected share is calculated from the probabilities, not drawn, so the same data always gives the same number.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from .records import Count

PARTS = (0.05, 0.10, 0.20)
CLEAR_GAP = 0.10  # the real share of the worst 20 % must be this much above chance
MIN_SPLITS = 100
_TINY = 1e-12  # less likely outcomes are left out

Verdict = Literal["piles up", "spread evenly", "too few to tell", "no faults"]


@dataclass(frozen=True, slots=True)
class Spread:
    """``real`` and ``chance``: share of all faults in the worst 5, 10 and 20 % of the splits."""

    splits: int
    with_faults: int
    checked: int
    fired: int
    real: tuple[float, ...]
    chance: tuple[float, ...]
    verdict: Verdict


def score(checked: int, fired: int, rate: float) -> float:
    """Fault rate for the ranking, pulled towards the common ``rate`` so that a short split does not rank first by chance.
    The pull is one fault in 1 / rate cases. A fixed number of cases would rank short clean splits above long ones with a rare fault."""
    return (fired + 1) / (checked + 1 / rate)


def _binomial(n: int, p: float) -> Iterator[tuple[int, float]]:
    """(k, probability) for every k that is not extremely unlikely, from the most likely one outwards."""
    if p >= 1:
        yield n, 1.0
        return
    top = min(n, int((n + 1) * p))
    log_top = math.lgamma(n + 1) - math.lgamma(top + 1) - math.lgamma(n - top + 1) + top * math.log(p) + (n - top) * math.log1p(-p)
    odds = p / (1 - p)
    value, k = math.exp(log_top), top
    while k <= n and value > _TINY:
        yield k, value
        value *= (n - k) / (k + 1) * odds
        k += 1
    value, k = math.exp(log_top), top
    while k > 0:
        value *= k / (n - k + 1) / odds
        k -= 1
        if value <= _TINY:
            return
        yield k, value


def _rounded(n: int) -> int:
    """Within 2 %, exact below 64: a few hundred different lengths instead of many thousand."""
    step = 1 << max(0, n.bit_length() - 6)
    return round(n / step) * step


def _worst_shares(cells: list[tuple[float, float, float]], splits: int) -> tuple[float, ...]:
    """``cells``: (score, faults per split, number of splits). The split at the border counts in part."""
    cells.sort(reverse=True)
    total = sum(faults * number for _, faults, number in cells)
    shares, seen, found, at = [], 0.0, 0.0, 0
    for room in (part * splits for part in PARTS):
        while at < len(cells) and seen + cells[at][2] <= room:
            _, faults, number = cells[at]
            seen, found, at = seen + number, found + faults * number, at + 1
        rest = (room - seen) * cells[at][1] if at < len(cells) else 0.0
        shares.append((found + rest) / total)
    return tuple(shares)


def spread(counts: Sequence[Count]) -> Spread:
    """The counts of one rule, one per split. Splits without a case do not count."""
    used = [c for c in counts if c.checked]
    checked, fired = sum(c.checked for c in used), sum(c.fired for c in used)
    with_faults = sum(c.fired > 0 for c in used)
    if not fired:
        return Spread(len(used), 0, checked, 0, (), (), "no faults")
    rate = fired / checked
    real = _worst_shares([(score(*c, rate), c.fired, 1) for c in used], len(used))
    lengths = Counter(_rounded(c.checked) for c in used)
    chance = _worst_shares([(score(n, k, rate), k, splits * p) for n, splits in lengths.items() for k, p in _binomial(n, rate)], len(used))
    verdict: Verdict = "spread evenly"
    if len(used) < MIN_SPLITS or chance[-1] > 1 - CLEAR_GAP:
        verdict = "too few to tell"
    elif real[-1] - chance[-1] >= CLEAR_GAP:
        verdict = "piles up"
    return Spread(len(used), with_faults, checked, fired, real, chance, verdict)

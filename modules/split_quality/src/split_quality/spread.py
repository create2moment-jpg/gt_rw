"""Do the faults pile up in a few splits, or is every split about equally good?

Rare faults pile up in some splits even when all splits are equally good. So the share of all faults that lies in the
worst splits is compared with the share expected by chance: fired ~ binomial(checked, common rate), ranked the same way.
The expected share is calculated from the probabilities. How far chance alone moves it comes from draws with a fixed
seed. So the same data always gives the same numbers.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Literal

from .records import Count

PARTS = (0.05, 0.10, 0.20)
CLEAR_GAP = 0.10  # the real share of the worst 20 % must be this much above chance
MIN_SPLITS = 100
DRAWS = 100
MAX_DRAWN = 1000  # splits per draw; with more splits chance moves less, by the square root of their number
_TINY = 1e-12  # less likely outcomes are left out

Verdict = Literal["piles up", "spread evenly", "too few to tell", "no faults"]


@dataclass(frozen=True, slots=True)
class Spread:
    """``real`` and ``chance``: share of all faults in the worst 5, 10 and 20 % of the splits.
    ``chance_sd``: standard deviation of the last ``chance`` between equally good datasets of this size."""

    splits: int
    with_faults: int
    checked: int
    fired: int
    real: tuple[float, ...]
    chance: tuple[float, ...]
    chance_sd: float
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


def _chance_sd(lengths: Mapping[int, int], splits: int, outcomes: Mapping[int, Sequence[tuple[int, float]]], rate: float) -> float:
    """Draws datasets of equally good splits with these lengths. ``outcomes``: length -> (faults, probability)."""
    every = [n for n in sorted(lengths) for _ in range(lengths[n])]
    drawn = min(splits, MAX_DRAWN)
    some = Counter(every[(2 * i + 1) * splits // (2 * drawn)] for i in range(drawn))
    table = [([(score(n, k, rate), k, 1) for k, _ in outcomes[n]], list(accumulate(p for _, p in outcomes[n])), number) for n, number in some.items()]
    draw = random.Random(0)
    shares = []
    for _ in range(DRAWS):
        cells: list[tuple[float, float, float]] = []
        for possible, chances, number in table:
            cells += draw.choices(possible, cum_weights=chances, k=number)
        if any(k for _, k, _ in cells):
            shares.append(_worst_shares(cells, drawn)[-1])
    return statistics.pstdev(shares) * math.sqrt(drawn / splits) if shares else 0.0


def spread(counts: Sequence[Count]) -> Spread:
    """The counts of one rule, one per split. Splits without a case do not count."""
    used = [c for c in counts if c.checked]
    checked, fired = sum(c.checked for c in used), sum(c.fired for c in used)
    with_faults = sum(c.fired > 0 for c in used)
    if not fired:
        return Spread(len(used), 0, checked, 0, (), (), 0.0, "no faults")
    rate = fired / checked
    real = _worst_shares([(score(*c, rate), c.fired, 1) for c in used], len(used))
    lengths = Counter(_rounded(c.checked) for c in used)
    outcomes = {n: list(_binomial(n, rate)) for n in lengths}
    chance = _worst_shares([(score(n, k, rate), k, splits * p) for n, splits in lengths.items() for k, p in outcomes[n]], len(used))
    sd = _chance_sd(lengths, len(used), outcomes, rate)
    verdict: Verdict = "spread evenly"
    if len(used) < MIN_SPLITS or chance[-1] > 1 - CLEAR_GAP:
        verdict = "too few to tell"
    elif real[-1] - chance[-1] >= max(CLEAR_GAP, 3 * sd):
        verdict = "piles up"
    elif 3 * sd > CLEAR_GAP:
        verdict = "too few to tell"
    return Spread(len(used), with_faults, checked, fired, real, chance, sd, verdict)

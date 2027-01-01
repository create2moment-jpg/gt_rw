"""How the faults are spread, and what a limit would leave out."""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

import pytest
from split_quality import Count, decide, load_policy
from split_quality.decide import join, judge
from split_quality.report import LIMITS, build, headline, next_step, text
from split_quality.spread import PARTS, score, spread

from .made_up import HEAD, RULE, drive, policy, record, split


def report(splits: Any, records: Any, p: Any = None) -> dict[str, Any]:
    p = p or load_policy()
    evidence = join(records, splits)
    return build(evidence, p, judge(evidence, p))


def drawn(rate: float, splits: int, draw: random.Random, worse: float = 1) -> list[Count]:
    """Every tenth split has ``worse`` times the fault rate."""
    lengths = [300 + 37 * i % 2200 for i in range(splits)]
    return [Count(n, sum(draw.random() < rate * (worse if i % 10 == 0 else 1) for _ in range(n))) for i, n in enumerate(lengths)]


def test_the_chance_is_what_many_draws_give() -> None:
    """The same as drawing: 60 draws of 300 equally good splits, ranked like the real ones."""
    draw, rate = random.Random(0), 0.004
    shares = []
    for _ in range(60):
        counts = drawn(rate, 300, draw)
        ranked = sorted(counts, key=lambda c: score(*c, rate), reverse=True)
        shares.append([sum(c.fired for c in ranked[:round(p * 300)]) / sum(c.fired for c in counts) for p in PARTS])
    for got, *many in zip(spread(drawn(rate, 300, draw)).chance, *shares, strict=True):
        assert got == pytest.approx(sum(many) / 60, abs=0.01)


def test_the_same_data_gives_the_same_chance_in_any_order() -> None:
    counts = drawn(0.004, 200, random.Random(1))
    assert spread(counts) == spread(counts[::-1])


@pytest.mark.parametrize(("rate", "splits"), [(0.0005, 1500), (0.004, 300), (0.03, 300)])
def test_equally_good_splits_are_not_called_bad(rate: float, splits: int) -> None:
    assert spread(drawn(rate, splits, random.Random(2))).verdict == "spread evenly"
    assert spread(drawn(rate, splits, random.Random(3), worse=12)).verdict == "piles up"


def unequal(splits: int, rate: float, draw: random.Random, worse: float = 1) -> list[Count]:
    """Lengths from 1 to 100,000, most of them short; every tenth split has ``worse`` times the fault rate."""
    lengths = [max(1, min(100_000, round(math.exp(draw.gauss(5.75, 1.9))))) for _ in range(splits)]
    return [Count(n, draw.binomialvariate(n, rate * (worse if i % 10 == 0 else 1))) for i, n in enumerate(lengths)]


@pytest.mark.parametrize(("splits", "runs"), [(100, 60), (300, 40), (3000, 8)])
def test_very_unequal_splits_do_not_pile_up_by_chance(splits: int, runs: int) -> None:
    """A fixed gap of 10 points called 15 to 20 % of such datasets with 100 splits bad, although all splits are equally good."""
    draw = random.Random(4)
    found = [spread(unequal(splits, 0.001, draw)) for _ in range(runs)]
    readings = Counter(s.verdict for s in found)
    assert readings["piles up"] <= runs * 0.05, readings
    gaps = [s.real[-1] - s.chance[-1] for s in found]
    spread_seen = math.sqrt(sum(g * g for g in gaps) / runs)
    assert sum(s.chance_sd for s in found) / runs == pytest.approx(spread_seen, rel=0.6)
    if splits == 100:
        assert readings["too few to tell"] > runs / 2


def test_bad_splits_are_still_found_among_unequal_ones() -> None:
    draw = random.Random(5)
    assert [spread(unequal(3000, 0.001, draw, worse=10)).verdict for _ in range(3)] == ["piles up"] * 3


def test_piling_up_is_not_called_a_reason_for_a_limit() -> None:
    """Equal splits, but one cause fires five cases: the numbers alone cannot tell this from bad splits."""
    draw = random.Random(6)
    splits = [split(i) for i in range(3000)]
    doc = report(splits, [record(s, 5 * draw.binomialvariate(200, 0.001)) for s in splits])
    assert doc["usages"]["train"]["spread"][1]["verdict"] == "piles up"
    assert "One bad track per split can cause this too" in next_step(doc) and "one bad track per split" in text(doc)


def test_when_nothing_can_be_told() -> None:
    assert spread([Count(100, 0)] * 200).verdict == "no faults"
    assert spread([]).verdict == "no faults"
    assert spread([Count(100, 50)] * 99).verdict == "too few to tell"
    assert spread([Count(1000, int(i == 0)) for i in range(1000)]).verdict == "too few to tell"  # one fault is always in one split
    assert spread([Count(100, 100)] * 200).real == pytest.approx(PARTS)


def test_a_rare_fault_ranks_above_a_short_clean_split() -> None:
    assert score(2500, 1, 0.0001) > score(300, 0, 0.0001)


def test_limits_by_group_with_unknown_as_its_own_row() -> None:
    splits = [split(0, time_of_day=("night", "dusk")), split(1, time_of_day=("night",)), split(2), split(3, kind=None), split(4), split(5)]
    records = [record(splits[0], 60), record(splits[1], 20), record(splits[2], 20, 49), record(splits[3], 1), record(splits[4], status="not_applicable")]
    (table,) = report(splits, records)["usages"]["train"]["limits"]
    rows = {(r["group"], r["value"]): (r["splits"], r["judged"], r["left_out"][LIMITS.index(0.01)], r["left_out"][LIMITS.index(0.02)]) for r in table["rows"]}
    assert rows == {("all", ""): (5, 3, 2, 1), ("label_kind", "auto"): (4, 2, 2, 1), ("label_kind", "unknown"): (1, 1, 0, 0), ("time_of_day", "dusk"): (1, 1, 1, 1),
                    ("time_of_day", "night"): (2, 2, 2, 1), ("time_of_day", "unknown"): (3, 1, 0, 0)}
    assert list(rows)[-1] == ("time_of_day", "unknown")


def test_every_state_is_counted_with_its_reason() -> None:
    splits = [split(i) for i in range(5)]
    records = [record(splits[0]), record(splits[1], status="failed", why="OSError"), record(splits[2], status="not_measurable", why="no frames"), record(splits[3], status="not_applicable", why="other task")]
    doc = report(splits, records)
    assert doc["usages"]["train"]["checks"]["labels"] == {"version": 1, "status": {"ok": 1, "failed": 1, "not_measurable": 1, "not_applicable": 1, "missing": 1},
                                                          "why": {"failed": {"OSError": 1}, "not_measurable": {"no frames": 1}, "not_applicable": {"other task": 1}}}
    assert headline(doc).startswith("PARTIAL, 1 missing and 1 failed of 5 splits. REPORT ONLY")
    assert "1 cannot judge, 1 failed, 1 missing" in text(doc) and "1 x no frames" in text(doc)


def test_a_policy_that_only_reports_says_what_it_would_do() -> None:
    splits = [split(i) for i in range(20)]
    doc = report(splits, [record(s, 900 if i < 3 else 0) for i, s in enumerate(splits)], policy(head=HEAD))
    assert "no list was written. This policy would leave out 3 of 20 train splits." in headline(doc)
    assert doc["usages"]["train"]["policy_by_group"][0] == {"group": "all", "value": "", "splits": 20, "left_out": 3}


@pytest.mark.parametrize(("rates", "words"), [((0.002, 0.05), "look at 30 cases each of jump"), ((0.01, 0.01), "nothing here speaks for a limit"), ((0.0, 0.0), "no faults")])
def test_the_next_step_follows_from_the_numbers(rates: tuple[float, float], words: str) -> None:
    assert words in next_step(report(*drive(300, {"jump": rates})))


def test_nothing_measured_is_never_a_success() -> None:
    splits = [split(0), split(1)]
    doc = report(splits, [record(s, status="not_measurable", why="no frames") for s in splits])
    assert "NOTHING MEASURED" in headline(doc) and "no split could be measured" in next_step(doc)


def test_an_unknown_label_kind_is_named() -> None:
    splits = [split(0), split(1, kind=None)]
    assert "1 cannot judge (1 because the label kind is unknown)" in text(report(splits, map(record, splits), policy(RULE + 'label_kind = "auto"\n', HEAD)))


def test_train_and_validation_stand_apart() -> None:
    splits = [split(0), split(1, "val")]
    doc = report(splits, map(record, splits), policy(RULE, HEAD))
    assert {u: d["splits"] for u, d in doc["usages"].items()} == {"train": 1, "val": 1}
    assert "VALIDATION (only reported, never filtered): 1 splits" in text(doc)


def test_the_sums_match() -> None:
    splits, records = drive(300, {"jump": (0.01, 0.1)})
    d = decide(records[:-7], splits, policy(head=HEAD))
    doc = report(splits, records[:-7], policy(head=HEAD))["usages"]["train"]
    assert sum(doc["verdicts"].values()) == len(d.verdicts) == doc["splits"] == 300
    assert doc["left_out"] == 300 - d.n_used == doc["verdicts"]["leave_out"]

"""One verdict per split: limits, abstaining, and when a list is refused."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Any

import pytest
from split_quality import Decision, DecisionError, InputError, Source, decide

from .made_up import HEAD, RULE, SELECT, policy, record, split


def one(fired: int, checked: int = 1000, rules: str = RULE, **more: Any) -> tuple[str, bool]:
    """Verdict and use of one split among nine good ones."""
    s = split(0, **more)
    others = [split(i) for i in range(1, 10)]
    v = decide([record(s, fired, checked), *map(record, others)], [s, *others], policy(rules)).verdicts[0]
    return v.verdict, v.use


def big(bad: int, n: int = 100, **groups: tuple[str, ...]) -> Any:
    """``n`` splits of which the first ``bad`` have too many faults and the groups."""
    splits = [split(i, **(groups if i < bad else {"time_of_day": ("day",)})) for i in range(n)]
    return splits, [record(s, 100 if i < bad else 0) for i, s in enumerate(splits)]


def test_a_rule_fires_above_its_limit_only() -> None:
    assert one(49) == one(50) == ("keep", True)
    assert one(51) == ("leave_out", False)


def test_too_few_cases_abstain_and_another_rule_can_still_judge() -> None:
    assert one(99, 99) == ("cannot_judge", True)
    assert one(100, 100) == ("leave_out", False)
    second = RULE.replace("jump", "double").replace("100", "10")
    assert one(99, 99, RULE + second) == ("keep", True)


def test_review_is_a_reason_and_keeps_the_split() -> None:
    s = split(0)
    d = decide([record(s, 500)], [s], policy(RULE.replace("leave_out", "review")))
    assert (d.verdicts[0].verdict, d.verdicts[0].use, d.verdicts[0].reasons[0].action) == ("keep", True, "review")


def test_a_rule_can_be_limited_to_one_kind_of_labels() -> None:
    auto = RULE + 'label_kind = "auto"\n'
    assert one(500, rules=auto, kind="auto") == ("leave_out", False)
    assert one(500, rules=auto, kind="manual") == ("keep", True)


def test_an_unknown_label_kind_does_not_pass_a_limited_rule_by() -> None:
    auto = RULE + 'label_kind = "auto"\n'
    s, others = split(0, kind=None), [split(i) for i in range(1, 200)]
    records = [record(s, 500), *map(record, others)]
    for choice, use in (("keep", True), ("leave_out", False)):
        d = decide(records, [s, *others], policy(auto, SELECT.replace('"keep"', f'"{choice}"').replace("0.9", "1.0")))
        v = d.verdicts[0]
        assert (v.verdict, v.use, [r.why for r in v.reasons]) == ("cannot_judge", use, ["label kind unknown"]) and v.measured and d.has_list
    assert one(500, rules=RULE, kind=None) == ("leave_out", False)
    assert one(500, rules=RULE + auto, kind=None) == ("leave_out", False)
    assert one(0, rules=RULE + auto, kind=None) == ("cannot_judge", True)


@pytest.mark.parametrize("what", ["failed", "not_measurable", "missing"])
@pytest.mark.parametrize(("choice", "use"), [("keep", True), ("leave_out", False)])
def test_without_a_result_nothing_is_good(what: str, choice: str, use: bool) -> None:
    splits = [split(i) for i in range(200)]
    records = [record(s) for s in splits[1:]] + ([] if what == "missing" else [record(splits[0], status=what, why="OSError")])
    d = decide(records, splits, policy(head=SELECT.replace('"keep"', f'"{choice}"')))
    assert (d.verdicts[0].verdict, d.verdicts[0].use) == ("cannot_judge", use)
    assert d.verdicts[0].has(what) and d.n_used == 199 + use == len(d.selected("train"))


def test_a_split_no_rule_concerns_is_never_dropped() -> None:
    splits = [split(0, kind="manual"), *(split(i) for i in range(1, 200))]
    d = decide(map(record, splits[1:]), splits, policy(RULE + 'label_kind = "auto"\n', SELECT.replace('"keep"', '"leave_out"')))
    assert (d.verdicts[0].verdict, d.verdicts[0].use) == ("cannot_judge", True)


def test_splits_of_another_task_stay_on_the_list_and_hide_nothing() -> None:
    splits, records = big(20)
    other = [split(i, time_of_day=("night",)) for i in range(1000, 2000)]
    records += [record(s, status="not_applicable") for s in other]
    d = decide(records, splits + other, policy())
    assert {v.verdict for v in d.verdicts[100:]} == {"not_applicable"} and len(d.selected("train")) == 1080
    protect = '[[protect]]\ngroup = "label_kind"\nvalue = "auto"\nmax_left_out = 0.1\nmin_known = 1.0\n'
    assert "20 of 100 splits" in decide(records, splits + other, policy(RULE + protect)).blocked[0]
    missing = decide(records[20:], splits + other, policy())
    assert "80.0% of the train splits are measured" in missing.blocked[0]


def test_validation_is_reported_and_never_left_out() -> None:
    val, train = split(0, "val"), [split(i) for i in range(1, 10)]
    strict = policy(head=SELECT.replace('"keep"', '"leave_out"'))
    d = decide([record(val, 900), *map(record, train)], [val, *train], strict)
    assert (d.verdicts[0].verdict, d.verdicts[0].use, d.verdicts[0].reasons[0].action) == ("keep", True, "report")
    assert val.split_id not in d.selected("train") and d.selected("val") == [val.split_id]
    assert decide(map(record, train), [val, *train], strict).verdicts[0].use
    assert decide([record(val)], [val], policy()).blocked == ("no train split can be judged",)


def blocked(d: Decision, *words: str) -> None:
    assert not d.has_list and len(d.blocked) == 1 and all(w in d.blocked[0] for w in words), d.blocked
    with pytest.raises(DecisionError, match="no list was written"):
        d.selected("train")


def test_no_list_from_a_part() -> None:
    splits = [split(i) for i in range(100)]
    assert decide(map(record, splits[10:]), splits, policy()).has_list
    blocked(decide(map(record, splits[11:]), splits, policy()), "89.0%", "90.0%")


def test_no_list_when_the_check_failed_too_often() -> None:
    splits = [split(i) for i in range(100)]
    records = [record(s, status="failed") if i < 2 else record(s) for i, s in enumerate(splits)]
    blocked(decide(records, splits, policy()), "failed on 2.0%")
    assert decide([record(splits[1]), *(r for r in records if r.split_id != splits[1].split_id)], splits, policy()).has_list


def protect(value: str = "night", left: float = 0.5, known: float = 0.9) -> Any:
    return policy(RULE + f'[[protect]]\ngroup = "time_of_day"\nvalue = "{value}"\nmax_left_out = {left}\nmin_known = {known}\n')


def test_protection() -> None:
    splits, records = big(10, time_of_day=("night", "dusk"))
    splits[9] = split(9, time_of_day=("night",))
    blocked(decide(records, splits, protect()), "10 of 10", "time_of_day = night", "50.0%")
    assert decide(records, splits, protect(left=1.0)).has_list
    blocked(decide(records, splits, protect("nigth")), "cannot be checked", "nigth")


def test_protection_needs_a_known_group() -> None:
    splits, records = big(11)
    blocked(decide(records, splits, protect("day")), "known for 89.0%", "90.0%")
    assert decide(records, splits, protect("day", known=0.89)).has_list
    splits[0] = split(0, time_of_day=("Unknown",))
    blocked(decide(records, splits, protect("day")), "known for 89.0%")


def test_no_empty_list() -> None:
    splits, records = big(5, 5)
    blocked(decide(records, splits, policy()), "no judged train split")


def test_report_mode_has_no_list_even_with_rules() -> None:
    splits, records = big(5)
    d = decide(records, splits, policy(head=HEAD))
    assert (d.n_expected, d.n_used, d.has_list) == (100, 95, False)
    with pytest.raises(DecisionError, match="only reports"):
        d.selected("train")


def test_the_order_of_the_records_does_not_matter_and_a_new_limit_is_a_new_decision() -> None:
    splits, records = big(5)
    first = decide(records, splits, policy())
    random.Random(1).shuffle(records)
    random.Random(2).shuffle(splits)
    assert decide(records, splits, policy()).digest == first.digest
    assert decide(records, splits, policy(RULE.replace("0.05", "0.06"))).digest != first.digest
    assert decide([record(splits[0], 1), *(r for r in records if r.split_id != splits[0].split_id)], splits, policy()).digest != first.digest


@pytest.mark.parametrize(("change", "words"), [
    ({"check_version": 2}, "different versions of its rules"),
    ({"rules_sha256": "r2"}, "different versions of its rules"),
    ({"source": Source("made_up", 4, "labels")}, "different dataset versions"),
    ({"split_id": "other"}, "not in the list"),
    ({"label_kind": "manual"}, "disagree"),
    ({"counts": {"jump": record(split(0)).counts["jump"]}}, "same counts"),
])
def test_mixed_input_is_refused(change: dict[str, Any], words: str) -> None:
    splits = [split(0), split(1)]
    with pytest.raises(InputError, match=words):
        decide([record(splits[0]), replace(record(splits[1]), **change)], splits, policy())


def test_twice_the_same_is_fine_and_two_different_ones_are_not() -> None:
    s = split(0)
    assert decide([record(s), record(s)], [s], policy()).digest == decide([record(s)], [s], policy()).digest
    with pytest.raises(InputError, match="two different records"):
        decide([record(s), record(s, 1)], [s], policy())
    with pytest.raises(InputError, match="more than once"):
        decide([record(s)], [s, s], policy())
    with pytest.raises(InputError, match="no records"):
        decide([], [s], policy())


@pytest.mark.parametrize(("old", "new", "words"), [("labels", "label", "no records of it"), ("jump", "jmup", "has no count jmup; it has double, jump")])
def test_a_rule_for_something_nobody_measured_is_refused(old: str, new: str, words: str) -> None:
    with pytest.raises(InputError, match=words):
        decide([record(split(0))], [split(0)], policy(RULE.replace(old, new)))

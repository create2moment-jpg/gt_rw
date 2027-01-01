"""What is stored: records, policies and the decision folder. Damaged or unclear input is refused with its place."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from split_quality import (
    Expected,
    InputError,
    Source,
    decide,
    load_policy,
    parse_policy,
    read_population,
    read_records,
    to_line,
)

from .made_up import HEAD, RULE, SELECT, SOURCE, policy, record, split, write


def test_records_and_splits_come_back_as_they_were(tmp_path: Path) -> None:
    splits = [split(0, time_of_day=("day", "dusk"), road=()), split(1, "val", None)]
    records = [record(splits[0], 3), record(splits[1], status="failed", why="OSError")]
    assert read_population(write(tmp_path / "p", splits)) == splits
    assert list(read_records([write(tmp_path / "a", records[:1]), write(tmp_path / "b", records[1:])])) == records


def changed(**values: Any) -> str:
    return json.dumps({**json.loads(to_line(record(split(0)))), **values})


@pytest.mark.parametrize(("line", "words"), [
    (to_line(record(split(0)))[:-9], "line 2"), ("[]", "not a JSON object"), (changed(schema="other/1"), "schema is"), (changed(schema="split_quality.measurement/2"), "newer split_quality"),
    (changed(more=1), "line 2: a field"), (changed(usage="test"), "never judged"), (changed(status="good"), "allowed are"), (changed(status="failed"), "needs a reason"), (changed(counts={}), "needs counts"),
    (changed(counts={"jump": {"checked": 1, "fired": 2}}), "fired <= checked"), (changed(counts={"jump": {"checked": 1.5, "fired": 1}}), "whole numbers"), (changed(split_id="a b"), "without spaces"),
    (changed(source={"dataset": "d", "version": 0, "label_stream": "l"}), "newest"),
])
def test_a_damaged_record_is_refused_with_its_line(tmp_path: Path, line: str, words: str) -> None:
    file = tmp_path / "r.jsonl"
    file.write_text(f"{to_line(record(split(1)))}\n{line}\n")
    with pytest.raises(InputError, match=words):
        list(read_records([file]))


def test_a_group_must_be_a_list(tmp_path: Path) -> None:
    file = tmp_path / "p.jsonl"
    file.write_text(json.dumps({**json.loads(to_line(split(0))), "groups": {"time_of_day": "night"}}))
    with pytest.raises(InputError, match="list of texts"):
        read_population(file)
    with pytest.raises(InputError, match="label_kind"):
        Expected("a", "train", None, SOURCE, {"label_kind": ("auto",)})
    with pytest.raises(InputError):
        Source("", 1, "labels")


def test_the_shipped_policy_only_reports() -> None:
    p = load_policy()
    assert (p.name, p.mode, p.rules, p.protect) == ("report_only", "report", (), ())


@pytest.mark.parametrize(("text", "words"), [
    ("x", "not a TOML"), ('name = "a"', "schema"), (SELECT, "at least one rule"), (HEAD + RULE.replace("[[rule]]", "[[rules]]"), r"\[\[rule\]\]"), (HEAD + RULE.replace("[[rule]]", "[rule]"), "two brackets"),
    (SELECT.replace("min_measured = 0.9\n", "") + RULE, "min_measured"), (SELECT.replace('cannot_judge = "keep"\n', "") + RULE, "cannot_judge"), (HEAD + RULE + "max = 1\n", "rule 1: unknown setting max"),
    (HEAD + RULE.replace("min_checked = 100\n", ""), "rule 1.*min_checked"), (HEAD + RULE.replace("0.05", "5"), "between 0 and 1"), (HEAD + RULE.replace("0.05", "true"), "between 0 and 1"),
    (HEAD + RULE.replace("leave_out", "drop"), "action"), (HEAD + RULE + 'label_kind = "automatic"\n', "label_kind"), (HEAD + 'mode = "filter"\n', "mode"),
    (HEAD + '[[protect]]\ngroup = "a"\nvalue = "b"\nmax_left_out = 0.1\n', "protect 1.*min_known"),
])
def test_an_unclear_policy_is_refused(text: str, words: str) -> None:
    with pytest.raises(InputError, match=words):
        parse_policy(text)


def test_a_valid_policy() -> None:
    p = policy()
    assert (p.mode, p.cannot_judge, p.min_measured, p.rules[0].max_share) == ("select", "keep", 0.9, 0.05)


def test_order_and_repeats_of_group_values_change_nothing() -> None:
    a, b = split(0, time_of_day=("night", "dusk", "night")), split(0, time_of_day=("dusk", "night"))
    assert a == b and to_line(a) == to_line(b)
    assert decide([record(a)], [a], load_policy()).digest == decide([record(b)], [b], load_policy()).digest


def test_a_policy_with_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    file = tmp_path / "p.toml"
    file.write_text(SELECT + RULE, encoding="utf-8-sig")
    assert load_policy(file) == policy()

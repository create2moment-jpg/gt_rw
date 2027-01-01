"""Turns records, the expected splits and a policy into one verdict per split. Reads no file and no dataset."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Literal, NamedTuple

from ._version import __version__
from .policy import Policy
from .records import UNKNOWN, Expected, InputError, Measurement, Source, Usage, canonical, digest, require, to_line

MAX_FAILED = 0.01  # more failed splits than this: a broken disk would look like a policy, so no list
Verdict = Literal["keep", "leave_out", "cannot_judge", "not_applicable"]


class DecisionError(ValueError):
    """The decision cannot be used as a list, or its files are damaged."""


class CheckInfo(NamedTuple):
    version: int
    rules_sha256: str


class Reason(NamedTuple):
    """``kind``: fired, too_few, label_kind_unknown, not_measurable, failed or missing. The numbers belong to a rule (fired,
    too_few); ``why`` to the other kinds. ``action`` is ``report`` for a validation split, which is never left out."""

    kind: str
    check: str
    count: str | None = None
    share: float | None = None
    limit: float | None = None
    checked: int | None = None
    action: str | None = None
    why: str | None = None


@dataclass(frozen=True, slots=True)
class SplitVerdict:
    split_id: str
    usage: Usage
    verdict: Verdict
    use: bool
    reasons: tuple[Reason, ...] = ()

    def has(self, kind: str) -> bool:
        return any(r.kind == kind for r in self.reasons)

    @property
    def measured(self) -> bool:
        return not any(r.kind in ("not_measurable", "failed", "missing") for r in self.reasons)

    def line(self) -> str:
        reasons = [{k: v for k, v in r._asdict().items() if v is not None} for r in self.reasons]
        return canonical({"split_id": self.split_id, "usage": self.usage, "verdict": self.verdict, "use": self.use, "reasons": reasons})


@dataclass(frozen=True, slots=True)
class Evidence:
    """Records and expected splits that fit together. Made by ``join``."""

    population: tuple[Expected, ...]
    records: Mapping[tuple[str, str], Measurement]  # (split id, check)
    checks: Mapping[str, CheckInfo]
    counts: Mapping[str, tuple[str, ...]]  # check -> names of its counts; empty when it measured nothing
    source: Source
    records_sha256: str
    population_sha256: str


@dataclass(frozen=True)
class Decision:
    """``blocked``: why no list may be written. A list exists only in mode ``select`` and when nothing blocks it."""

    policy: Policy
    source: Source
    checks: Mapping[str, CheckInfo]
    verdicts: tuple[SplitVerdict, ...]
    blocked: tuple[str, ...]
    records_sha256: str
    population_sha256: str
    tool_version: str = __version__

    def _train(self) -> list[SplitVerdict]:
        return [v for v in self.verdicts if v.usage == "train"]

    @property
    def n_expected(self) -> int:
        """Train splits of the dataset version."""
        return len(self._train())

    @property
    def n_used(self) -> int:
        """Train splits that the policy keeps in use. In mode ``report``: would keep."""
        return sum(v.use for v in self._train())

    @property
    def has_list(self) -> bool:
        return self.policy.mode == "select" and not self.blocked

    def selected(self, usage: Usage) -> list[str]:
        """The sorted ids to use. Raises when there is no list, and never returns an empty one."""
        if self.policy.mode != "select":
            raise DecisionError("this decision only reports, it has no list; use a policy with mode select")
        if self.blocked:
            raise DecisionError(f"no list was written: {'; '.join(self.blocked)}")
        ids = sorted(v.split_id for v in self.verdicts if v.usage == usage and v.use)
        if not ids:
            raise DecisionError(f"the decision has no {usage} splits")
        return ids

    def header(self) -> dict[str, object]:
        """Everything the decision rests on, as JSON; the digest covers all of it."""
        return {
            "tool_version": self.tool_version, "policy": self.policy.name, "mode": self.policy.mode, "policy_text": self.policy.text,
            "source": asdict(self.source), "checks": {name: c._asdict() for name, c in self.checks.items()},
            "sha256": {"records": self.records_sha256, "population": self.population_sha256, "verdicts": digest(v.line() for v in self.verdicts)},
            "train_splits": self.n_expected, "train_splits_used": self.n_used, "blocked": list(self.blocked), "has_list": self.has_list,
        }

    @cached_property
    def digest(self) -> str:
        return digest([canonical(self.header())])


def join(records: Iterable[Measurement], population: Sequence[Expected]) -> Evidence:
    """Checks that everything belongs to one dataset version and that no split has two different records."""
    require(bool(population), "the list of expected splits is empty")
    splits = {s.split_id: s for s in population}
    require(len(splits) == len(population), f"{len(population) - len(splits)} splits are in the list of expected splits more than once")
    source = population[0].source
    require(all(s.source == source for s in population), "the list of expected splits mixes dataset versions or label streams")
    found: dict[tuple[str, str], Measurement] = {}
    checks: dict[str, CheckInfo] = {}
    counts: dict[str, tuple[str, ...]] = {}
    for r in records:
        split = splits.get(r.split_id)
        require(r.source == source, "records and expected splits come from different dataset versions or label streams")
        if split is None:
            raise InputError("a record belongs to a split that is not in the list of expected splits")
        require((r.usage, r.label_kind) == (split.usage, split.label_kind), "a record and the list of expected splits disagree on usage or label kind")
        info = CheckInfo(r.check_version, r.rules_sha256)
        require(checks.setdefault(r.check, info) == info, f"the records of {r.check} were made by different versions of its rules; measure again with one version")
        require(found.setdefault((r.split_id, r.check), r) == r, f"a split has two different records of {r.check}")
        if r.status == "ok":
            names = tuple(sorted(r.counts))
            require(counts.setdefault(r.check, names) == names, f"the records of {r.check} do not all have the same counts")
    require(bool(found), "there are no records")
    ordered = tuple(splits[i] for i in sorted(splits))
    return Evidence(ordered, found, dict(sorted(checks.items())), {c: counts.get(c, ()) for c in sorted(checks)}, source,
                    digest(to_line(found[k]) for k in sorted(found)), digest(map(to_line, ordered)))


def _judge(split: Expected, evidence: Evidence, policy: Policy) -> SplitVerdict:
    rules = [r for r in policy.rules if r.label_kind in (None, split.label_kind)]
    unclear = [r for r in policy.rules if r.label_kind and not split.label_kind]  # may concern the split or not
    checks = sorted({r.check for r in (*rules, *unclear)}) or list(evidence.checks)
    found = {c: evidence.records.get((split.split_id, c)) for c in checks}
    if all(r is not None and r.status == "not_applicable" for r in found.values()):
        return SplitVerdict(split.split_id, split.usage, "not_applicable", True)
    train = split.usage == "train"
    reasons = [Reason("label_kind_unknown", check, why="label kind unknown") for check in sorted({r.check for r in unclear})]
    for check, record in found.items():
        if record is None:
            reasons.append(Reason("missing", check))
        elif record.status in ("failed", "not_measurable"):
            reasons.append(Reason(record.status, check, why=record.why))
    judged = 0
    for rule in rules:
        record = found[rule.check]
        if record is None or record.status != "ok":
            continue
        checked, fired = record.counts[rule.count]
        if checked < rule.min_checked:
            reasons.append(Reason("too_few", rule.check, rule.count, checked=checked))
            continue
        judged += 1
        if fired / checked > rule.max_share:
            reasons.append(Reason("fired", rule.check, rule.count, round(fired / checked, 6), rule.max_share, checked, rule.action if train else "report"))
    verdict: Verdict = "keep"
    if any(r.action == "leave_out" for r in reasons):
        verdict = "leave_out"
    elif any(r.count is None for r in reasons) or (rules and not judged):
        verdict = "cannot_judge"
    drop = verdict == "leave_out" or (verdict == "cannot_judge" and policy.cannot_judge == "leave_out")
    return SplitVerdict(split.split_id, split.usage, verdict, not (drop and train and (rules or unclear)), tuple(reasons))


def _blocked(evidence: Evidence, policy: Policy, verdicts: Sequence[SplitVerdict]) -> tuple[str, ...]:
    """What speaks against a list. Splits that no check concerns are left aside: they would hide a loss."""
    if not policy.rules:
        return ()
    pairs = [(s, v) for s, v in zip(evidence.population, verdicts, strict=True) if s.usage == "train" and v.verdict != "not_applicable"]
    if not pairs:
        return ("no train split can be judged",)
    out = []
    measured = sum(v.measured for _, v in pairs) / len(pairs)
    if policy.min_measured is not None and measured < policy.min_measured:
        out.append(f"{measured:.1%} of the train splits are measured, the policy asks for {policy.min_measured:.1%}")
    failed = sum(v.has("failed") for _, v in pairs) / len(pairs)
    if failed > MAX_FAILED:
        out.append(f"the check failed on {failed:.1%} of the train splits, allowed is {MAX_FAILED:.0%}")
    for p in policy.protect:
        known = sum(s.values(p.group) != (UNKNOWN,) for s, _ in pairs) / len(pairs)
        members = [v for s, v in pairs if p.value in s.values(p.group)]
        lost = sum(not v.use for v in members)
        if known < p.min_known:
            out.append(f"{p.group} is known for {known:.1%} of the train splits, the protection asks for {p.min_known:.1%}")
        elif not members:
            out.append(f"the protection of {p.group} = {p.value} cannot be checked: no train split has this value")
        elif lost / len(members) > p.max_left_out:
            out.append(f"{lost} of {len(members)} splits with {p.group} = {p.value} would go ({lost / len(members):.1%}), allowed is {p.max_left_out:.1%}")
    if not any(v.use for _, v in pairs):
        out.append("no judged train split would be left")
    return tuple(out)


def judge(evidence: Evidence, policy: Policy) -> Decision:
    for rule in policy.rules:
        names = evidence.counts.get(rule.check)
        require(names is not None, f"the policy has a rule for the check {rule.check}, but there are no records of it")
        require(not names or rule.count in names, f"the check {rule.check} has no count {rule.count}; it has {', '.join(names or ())}")
    verdicts = tuple(_judge(s, evidence, policy) for s in evidence.population)
    return Decision(policy, evidence.source, evidence.checks, verdicts, _blocked(evidence, policy, verdicts), evidence.records_sha256, evidence.population_sha256)


def decide(records: Iterable[Measurement], population: Sequence[Expected], policy: Policy) -> Decision:
    """One verdict for every expected split. Raises ``InputError`` when the input does not fit together."""
    return judge(join(records, population), policy)

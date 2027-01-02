"""Cases, answers and what follows from them. Standard library only, nothing of the workbench.

A share of wrong labels is estimated from the fair draw alone, and only from its first cases without a gap, at the end of a block of ``BLOCK``: whoever stops
when the number looks good, or leaves out the hard cases, would bend it.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

SCHEMA = "label_judgement"
VERSION = 1
JUDGED = ("label_wrong", "label_fine", "unsure")
VERDICTS = (*JUDGED, "skipped", "withdrawn")          # withdrawn: the answer was taken back, the case is open again
ORDERS = ("random", "largest")
BLOCK = 30
LEAST = 10          # fewer judged cases give no range
Z95 = 1.959963984540054
TOLERANCE = {"m": 0.05, "deg": 1.0, "frames": 0.0}          # a label that moved by more is another label: judge it again
_UNITS = {"x_m": "m", "y_m": "m", "length_m": "m", "yaw_deg": "deg"}

COARSE_M = 10.0          # cells for the order of cases: much larger than the difference between two nights
SAME_PLACE_M = 2.0          # the match distance: closer, in the same frames, is the same object

State = Literal["open", "skipped", "changed", "other_models", "counts"]


@dataclass(frozen=True)
class Case:
    """One suspicion about one label. ``seen``: class, x_m, y_m, length_m, yaw_deg, value and unit as they are now."""

    source: str
    rule: str
    label_kind: str | None
    usage: str          # train | test, says the server
    recording_key: str
    label_stream: str
    track_id: str
    frame_time_ns: int
    frame_index: int
    object_key: str
    seen: Mapping[str, Any]
    distance_m: float | None = None
    note: str = ""          # what the rule says about it
    known_as: str | None = None          # the id, for a case that is no label and so has no track number (see ``recognise``)
    compare: bool = True          # False: the boxes of a model move with every run, which makes no new case
    models: str = ""          # digest of the models that raised it; an answer about the cases of other models does not count here
    boxes: tuple[Sequence[Any], ...] = ()          # what to draw when there is no label

    @property
    def case_id(self) -> str:
        """The same label in a new dataset version has the same id: no key with a version in it, no place in a list."""
        if self.known_as is not None:
            return self.known_as
        parts = ("case/1", self.source, self.rule, self.label_stream, self.recording_key, self.track_id, self.frame_time_ns)
        return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class CaseList:
    """The cases of one rule and kind of label. Only ``draw`` is fair; ``largest`` is for finding errors."""

    rule: str
    label_kind: str | None
    usage: str
    unit: str
    draw: tuple[Case, ...]
    largest: tuple[Case, ...]
    fired: int
    sequences: int          # the draw could choose from
    unclear: int          # left out: the track number is not unique in its frame
    largest_sequence_share: float | None

    def cases(self, order: str) -> tuple[Case, ...]:
        return self.draw if order == "random" else self.largest


@dataclass(frozen=True)
class Answer:
    """The last answer to a case. ``record``: the stored line."""

    verdict: str
    note: str
    at: str
    seen: Mapping[str, Any]
    record: Mapping[str, Any] = field(repr=False)


def newer(doc: object) -> bool:
    """Was this line written by a later version of the workbench?"""
    name, _, version = str(doc.get("schema") if isinstance(doc, Mapping) else "").partition("/")
    return name == SCHEMA and version.isdecimal() and int(version) > VERSION


def read_answer(doc: object) -> tuple[str, Answer]:
    """(case id, answer) of a stored line; ``ValueError`` when it is not one."""
    if not isinstance(doc, Mapping) or doc.get("schema") != f"{SCHEMA}/{VERSION}" or doc.get("verdict") not in VERDICTS:
        raise ValueError("not an answer")
    seen = doc.get("seen")
    texts = [doc.get(k) for k in ("case_id", "note", "at", "usage")]
    if not all(isinstance(t, str) for t in texts) or not isinstance(seen, Mapping) or not all(_number_or_none(seen.get(k)) for k in (*_UNITS, "value")):
        raise ValueError("an answer with a missing or wrong field")
    return str(doc["case_id"]), Answer(str(doc["verdict"]), str(doc["note"]), str(doc["at"]), seen, doc)


def _number_or_none(v: object) -> bool:
    return v is None or (isinstance(v, int | float) and not isinstance(v, bool))


def make_record(case: Case, verdict: str, note: str, order: str, *, id: str, at: str, facts: Mapping[str, str], reviewer: str = "A") -> dict[str, Any]:
    """The line that is stored. ``facts``: dataset_version and rules_sha256, for information; of a case of several models also models and models_sha256."""
    return {"schema": f"{SCHEMA}/{VERSION}", "id": id, "at": at, "reviewer": reviewer, "case_id": case.case_id, "source": case.source, "rule": case.rule, "label_kind": case.label_kind,
            "usage": case.usage, "verdict": verdict, "note": note, "recording_key": case.recording_key, "label_stream": case.label_stream, "track_id": case.track_id,
            "frame_time_ns": case.frame_time_ns, "frame_index": case.frame_index, "seen": dict(case.seen), "order": order, **facts}


def order_of(earlier: Answer | None, order: str) -> str:
    """The order an answer is stored with. A case of the fair draw stays one when somebody judges it again, or takes the answer back, in another order."""
    return "random" if earlier is not None and earlier.record.get("order") == "random" else order


def label_changed(now: Mapping[str, Any], then: Mapping[str, Any]) -> bool:
    """Is the label another one than the one that was judged? ``value`` contains the frames beside it, so a corrected neighbour is noticed too."""
    units = {**_UNITS, "value": str(now.get("unit") or "")}
    return now.get("class") != then.get("class") or any(_apart(now.get(k), then.get(k), unit) for k, unit in units.items())


def _apart(a: float | None, b: float | None, unit: str) -> bool:
    if a is None or b is None:
        return a is not b
    d = abs(a - b)
    if unit == "deg":
        d = min(d % 360.0, 360.0 - d % 360.0)
    return d > TOLERANCE.get(unit, 0.0) + 1e-9


def state_of(case: Case, answer: Answer | None) -> State:
    if answer is None or answer.verdict == "withdrawn":
        return "open"
    if case.models and answer.record.get("models_sha256") != case.models:
        return "other_models"
    if answer.verdict == "skipped":
        return "skipped"
    return "changed" if case.compare and label_changed(case.seen, answer.seen) else "counts"


# ------------------------------------------------------------------------------------------------ cases without a track number


@dataclass(frozen=True)
class Recognised:
    """``cases`` in the order given, with the id of the answer each was recognised by. ``unclear``: ids of cases that could be meant by the answers to two objects, or share one with another object.
    ``drawn``: ids that were judged in the random order before."""

    cases: tuple[Case, ...]
    unclear: frozenset[str]
    drawn: frozenset[str]


def _apart_m(a: Sequence[Sequence[float]], b: Mapping[int, tuple[float, float]]) -> float:
    """Mean distance over the frames both have; infinite without one."""
    d = [math.hypot(x - b[t][0], y - b[t][1]) for t, x, y in a if t in b]
    return sum(d) / len(d) if d else math.inf


def recognise(cases: Sequence[Case], answers: Mapping[str, Answer]) -> Recognised:
    """Find the earlier answers about the same objects by their place over time (``seen["points"]``: [frame time, x, y] in the axes of our car). The class and the rule do not
    matter, because the question was about the object. An answer with exactly these points is about this case. Else, two cases near one answer, or two answers near one case, that are seen at
    the same time are two objects beside each other: unclear. Never at the same time, they are pieces of one object: the answer goes to one piece, the others are new cases."""
    about: dict[tuple[str, str, str], list[tuple[str, Sequence[Any], dict[int, tuple[float, float]]]]] = {}
    for case_id, a in answers.items():
        if points := _points(a.seen.get("points")):
            r = a.record
            about.setdefault((str(r.get("source")), str(r.get("label_stream")), str(r.get("recording_key"))), []).append((case_id, points, {t: (x, y) for t, x, y in points}))
    near: list[dict[str, set[int]]] = []          # per case: answer -> its frame times
    times: list[set[int]] = []
    known: dict[int, str] = {}
    for i, c in enumerate(cases):
        mine = _points(c.seen.get("points"))
        here = about.get((c.source, c.label_stream, c.recording_key), [])
        times.append({t for t, _, _ in mine})
        near.append({case_id: set(at) for case_id, _, at in here if _apart_m(mine, at) < SAME_PLACE_M})
        same = next((case_id for case_id, points, _ in here if points == mine and case_id not in known.values()), None)
        if same is not None:
            known[i] = same
    of_answer: dict[str, list[set[int]]] = {}
    for i, ids in enumerate(near):
        for case_id in ids:
            of_answer.setdefault(case_id, []).append(times[i])
    beside = {case_id for case_id, some in of_answer.items() if _at_once(some)}
    unclear = {i for i, ids in enumerate(near) if i not in known and (_at_once(list(ids.values())) or beside & ids.keys())}
    drawn = {case_id for case_id, a in answers.items() if a.record.get("order") == "random"}
    pairs = [(case_id not in drawn, cases[i].case_id != case_id, -len(times[i] & at), i, case_id) for i, ids in enumerate(near) if i not in known and i not in unclear for case_id, at in ids.items()]
    for *_, i, case_id in sorted(pairs):          # the drawn ones first, then the piece that has the id by itself, then most frames in common
        if i not in known and case_id not in known.values():
            known[i] = case_id
    out = tuple(replace(c, known_as=known[i]) if i in known else c for i, c in enumerate(cases))
    return Recognised(out, frozenset(cases[i].case_id for i in unclear), frozenset(drawn & {c.case_id for c in out}))


def _at_once(some: Sequence[set[int]]) -> bool:
    """Do two of these have a frame in common?"""
    return sum(map(len, some)) > len(set().union(*some))


def _points(v: object) -> list[tuple[int, float, float]]:
    """Points of a case or a stored line; what does not look like points recognises nothing."""
    if not isinstance(v, Sequence) or isinstance(v, str):
        return []
    rows = [p for p in v if isinstance(p, Sequence) and not isinstance(p, str) and len(p) == 3 and all(isinstance(n, int | float) and not isinstance(n, bool) and math.isfinite(n) for n in p)]
    return [(int(t), float(x), float(y)) for t, x, y in rows] if len(rows) == len(v) else []


def draw_one_each(found: Recognised) -> tuple[Case, ...]:
    """One case per sequence, the sequences in the order the cases come in: the one that was drawn and judged before, else the one that is seen first, and of those the
    one in the first coarse cell: boxes that lie a little beside in another night do not change the choice."""
    def first(c: Case) -> tuple[Any, ...]:
        t, x, y = (_points(c.seen.get("points")) or [(c.frame_time_ns, 0.0, 0.0)])[0]
        return c.case_id not in found.drawn, t, x // COARSE_M, y // COARSE_M, y, x, c.case_id

    of: dict[str, list[Case]] = {}
    for c in found.cases:
        if c.case_id not in found.unclear:
            of.setdefault(c.recording_key, []).append(c)
    return tuple(min(some, key=first) for some in of.values())


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95 % range of a share, ``k`` of ``n`` (n > 0), by Wilson."""
    p, z = k / n, Z95
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (middle - half) / (1 + z * z / n)), min(1.0, (middle + half) / (1 + z * z / n))


def _range(verdicts: Sequence[str]) -> dict[str, int]:
    """From "every unsure label is fine" to "every unsure label is wrong", in whole percent."""
    n, wrong, unsure = len(verdicts), verdicts.count("label_wrong"), verdicts.count("unsure")
    return {"judged": n, "wrong": wrong, "fine": n - wrong - unsure, "unsure": unsure,
            "low_percent": round(100 * wilson(wrong, n)[0]), "high_percent": round(100 * wilson(wrong + unsure, n)[1])}


def _next(cases: Sequence[Case], states: Sequence[State]) -> str | None:
    """The first case without an answer that counts; the skipped ones come last."""
    for wanted in (("open", "changed", "other_models"), ("skipped",)):
        for case, state in zip(cases, states, strict=True):
            if state in wanted:
                return case.case_id
    return None


def summarise(found: CaseList, answers: Mapping[str, Answer], order: str = "random") -> dict[str, Any]:
    """How far the judging is and, for the fair draw, the share of sequences whose label is wrong.

    ``of`` cases in the list, ``judged`` of them with an answer that counts; ``goal`` the end of the block in progress and ``in_block`` the judged cases up to there;
    ``block_end`` the block is complete. ``new_before``, ``changed_before``, ``skipped_before``: cases before the last judged one that still need an answer.
    ``range`` or ``no_range``: block_open | too_few | no_cases | largest_first. For cases of several models also ``other_models``: judged about other models, open here."""
    cases = found.cases(order)
    states = [state_of(c, answers.get(c.case_id)) for c in cases]
    of, judged = len(cases), states.count("counts")
    last = max((i for i, s in enumerate(states) if s == "counts"), default=0)
    wrong = {c.case_id for c in (*found.draw, *found.largest) if (a := answers.get(c.case_id)) is not None and a.verdict == "label_wrong" and state_of(c, a) == "counts"}
    out: dict[str, Any] = {"order": order, "of": of, "judged": judged, **{f"{name}_before": states[:last].count(s) for name, s in (("new", "open"), ("changed", "changed"), ("skipped", "skipped"))},
                           "found_wrong": len(wrong), "range": None}
    if any(c.models for c in cases):
        out["other_models"] = states.count("other_models")          # judged when other models were asked: the rate belongs to one set of models
    if order != "random":
        return {**out, "goal": of, "in_block": judged, "block_end": 0 < of == judged, "next_case_id": _next(cases, states), "no_range": "largest_first"}
    whole = next((i for i, s in enumerate(states) if s != "counts"), of)          # the first cases without a gap
    goal = min(of, max(1, math.ceil(whole / BLOCK)) * BLOCK)
    end = 0 < whole == goal
    scope = of if end else goal
    used = of if whole == of else whole // BLOCK * BLOCK
    if used >= LEAST:
        out["range"] = _range([answers[c.case_id].verdict for c in cases[:used]])
    return {**out, "goal": goal, "in_block": states[:goal].count("counts"), "block_end": end, "next_case_id": _next(cases[:scope], states[:scope]),
            "no_range": None if out["range"] else "no_cases" if not of else "too_few" if used else "block_open"}

"""Where the cases come from. A source is one entry in ``SOURCES``: its rules in plain words, when its cases are out of date, and how they are fetched.
A source with ``on_request`` takes minutes: only its ``start`` calculates, everything else uses what is there or says :class:`NotCalculated`.

``CaseLists`` keeps what was fetched, so that an answer never waits for a calculation.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..api.errors import StoreError
from ..resources.registry import MappingCache
from ..sensor_state_view.metrics import Metrics
from .core import Answer, Case, CaseList, draw_one_each, recognise

KEEP = 4          # stores (or states of a store) whose cases are kept
_CASE_BYTES = 2000


class ListChanged(StoreError):
    status = 409
    code = "list_changed"


class NotCalculated(StoreError):
    """``details``: the state of the source, as ``summary`` gives it."""

    status = 409
    code = "not_calculated"


@dataclass(frozen=True)
class Loaded:
    """All cases of a source. ``facts``: dataset_version and rules_sha256, stored with every answer. ``about``: what the page says about all of them."""

    lists: Mapping[tuple[str, str | None], CaseList]
    facts: Mapping[str, str]
    about: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OnRequest:
    """A search that somebody starts. All three answer with the state: ``{"state": "ready" | ..., ...}``."""

    state: Callable[[Metrics], dict[str, Any]]
    start: Callable[[Metrics], dict[str, Any]]
    cancel: Callable[[Metrics], dict[str, Any]]


@dataclass(frozen=True)
class Source:
    rules: Mapping[str, str]          # rule -> what may be wrong, for people
    key: Callable[[Metrics], tuple]          # changes when the cases may be others; quick
    load: Callable[[Metrics, str, Mapping[str, Answer]], Loaded]          # (metrics, browser tab, earlier answers); may calculate, unless ``on_request``
    on_request: OnRequest | None = None


def from_gt_quality(metrics: Metrics, client: str, answers: Mapping[str, Answer]) -> Loaded:
    answer = metrics.gt_quality({"client": client})["answer"]
    if "usage" not in answer:
        raise StoreError("The sensor_state module is older than this workbench and gives no fair draw of cases. Update modules/sensor_state together with the workbench, then press Try again.")
    lists = {(r["rule"], k["label_kind"]): _case_list(answer, k["label_kind"], r) for k in answer["kinds"] for r in k["rules"] if "draw" in r}
    return Loaded(lists, {"dataset_version": str(answer["dataset_version"]), "rules_sha256": str(answer["rules_sha256"])})


def _case_list(answer: Mapping[str, Any], kind: str | None, rule: Mapping[str, Any]) -> CaseList:
    def case(c: Mapping[str, Any]) -> Case:
        seen = {**{k: c[k] for k in ("class", "x_m", "y_m", "length_m", "yaw_deg", "value")}, "unit": rule["unit"]}
        return Case("gt_quality", rule["rule"], kind, answer["usage"], c["recording_key"], answer["label_stream"], c["track_id"], c["frame_time_ns"], c["frame_index"], c["object_key"],
                    seen, c["distance_m"], c["note"])

    return CaseList(rule["rule"], kind, answer["usage"], rule["unit"], tuple(map(case, rule["draw"])), tuple(case(c) for c in rule["cases"] if c["clear_identity"]), rule["fired"],
                    rule["draw_recordings"], rule["unclear_identity"], rule["largest_sequence_share"])


def from_missing_labels(metrics: Metrics, client: str, answers: Mapping[str, Answer]) -> Loaded:
    """Objects several models see and nobody labelled. They have no track number: an earlier answer is found again by the place, BEFORE the draw, because a chain that starts
    one frame earlier would else be a new case and its answer lost."""
    answer = metrics.missing_labels.answer()
    if answer is None:
        raise NotCalculated("The search for missing labels was not run on these results yet. Start it on the page GT quality.", metrics.missing_labels.state())
    names = {m["id"]: m["name"] for m in answer["models"]}
    models = metrics.missing_labels.choice().digest
    lists = {(answer["rule"], k["label_kind"]): _missing_list(answer, k, names, models, answers) for k in answer["kinds"]}
    about = {"models": list(names.values()), "searched": answer["searched"]["text"], "range_unknown": [m["name"] for m in answer["models"] if not m["evaluation_range_known"]],
             "box_columns": answer["box_columns"],
             "kinds": [{k: v for k, v in kind.items() if k not in ("suspicions", "largest")} for kind in answer["kinds"]]}
    return Loaded(lists, {"dataset_version": str(answer["dataset_version"]), "rules_sha256": str(answer["rules_sha256"]), "models_sha256": models, "models": "; ".join(names.values())}, about)


def _missing_list(answer: Mapping[str, Any], kind: Mapping[str, Any], names: Mapping[str, str], models: str, answers: Mapping[str, Answer]) -> CaseList:
    def case(c: Mapping[str, Any]) -> Case:
        t, x, y = c["points"][0]
        # the class keeps two objects apart that the models see at one place, a car and a truck
        ident = "|".join(map(str, ("case/1", "missing_labels", answer["label_stream"], c["recording_key"], t, f"{x:.1f}", f"{y:.1f}", c["class"])))
        seen = {**{k: c[k] for k in ("class", "x_m", "y_m", "z_m", "length_m", "width_m", "height_m", "yaw_deg")}, "value": c["frames"], "unit": "frames", "first_frame_index": c["first_frame_index"],
                "last_frame_index": c["last_frame_index"], "seen_by": [names[m] for m in c["seen_by"]], "points": c["points"]}
        return Case("missing_labels", answer["rule"], kind["label_kind"], answer["usage"], c["recording_key"], answer["label_stream"], "", c["frame_time_ns"], c["frame_index"], "", seen, c["distance_m"],
                    known_as=hashlib.sha256(ident.encode("utf-8")).hexdigest()[:32], compare=False, models=models, boxes=tuple([names[b[0]], *b[1:]] for b in c["boxes"]))

    fair, largest = (list(map(case, kind[k])) for k in ("suspicions", "largest"))
    both = {c.case_id: c for c in (*fair, *largest)}          # each is recognised once, with the id it has without an answer as the key
    found = recognise(list(both.values()), answers)
    now = dict(zip(both, found.cases, strict=True))
    draw = draw_one_each(replace(found, cases=tuple(now[c.case_id] for c in fair)))
    return CaseList(answer["rule"], kind["label_kind"], answer["usage"], "frames", draw, tuple(c for c in (now[c.case_id] for c in largest) if c.case_id not in found.unclear), kind["fired"], kind["fired_recordings"], len(found.unclear), kind["largest_sequence_share"])


SOURCES: dict[str, Source] = {
    "gt_quality": Source({
        "jump": "The box is beside the line between the frames before and after",
        "turn_around": "The heading turns around between two frames",
        "class_change": "The class is not the one most frames of the track have",
        "size_change": "The length is not the usual one of the track",
        "hole": "The track has no label in the frames before this one",
        "broken": "The track ends and another one goes on in its place",
        "double": "Two boxes are at the same place",
        "empty": "There is no lidar point in the box",
    }, lambda metrics: metrics.gt_quality_key(), from_gt_quality),
    "missing_labels": Source({"several_models": "Several models see an object here and no label explains it"}, lambda metrics: metrics.missing_labels.key(), from_missing_labels,
                             OnRequest(lambda m: m.missing_labels.state(), lambda m: m.missing_labels.start(), lambda m: m.missing_labels.cancel())),
}


class CaseLists:
    """The cases of the last ``KEEP`` stores, registered with the memory budget of the workbench."""

    def __init__(self) -> None:
        self._kept: OrderedDict[tuple, Loaded] = OrderedDict()
        self._cache = MappingCache("label_review.cases", self._kept, max_items=KEEP, sizer=lambda v: _CASE_BYTES * sum(len(x.draw) + len(x.largest) for x in v.lists.values()))

    def kept(self, source: str, metrics: Metrics) -> Loaded:
        """Without any calculation; :class:`ListChanged` when they are not here (any more)."""
        with self._cache.lock:
            hit = self._kept.get((source, *SOURCES[source].key(metrics)))
            self._cache.touch(hit is not None)
        if hit is None:
            raise ListChanged("The list of cases has changed since it was opened. Open it again; your earlier answers are kept.")
        return hit

    def load(self, source: str, metrics: Metrics, client: str, answers: Mapping[str, Answer]) -> Loaded:
        """The cases as they are now; calculated when they are not here, or :class:`NotCalculated` for a source that only calculates on request."""
        try:
            return self.kept(source, metrics)
        except ListChanged:
            key = (source, *SOURCES[source].key(metrics))          # before the calculation: a store that changes meanwhile is asked again
            got = SOURCES[source].load(metrics, client, answers)
            with self._cache.lock:
                self._kept[key] = got
            self._cache.added(key)
            return got

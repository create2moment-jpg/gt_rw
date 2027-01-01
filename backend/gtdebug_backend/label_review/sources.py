"""Where the cases come from. A source is one entry in ``SOURCES``: its rules in plain words, when its cases are out of date, and how they are fetched.

``CaseLists`` keeps what was fetched, so that an answer never waits for a calculation.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..api.errors import StoreError
from ..resources.registry import MappingCache
from ..sensor_state_view.metrics import Metrics
from .core import Case, CaseList

KEEP = 4          # stores (or states of a store) whose cases are kept
_CASE_BYTES = 2000


class ListChanged(StoreError):
    status = 409
    code = "list_changed"


@dataclass(frozen=True)
class Loaded:
    """All cases of a source. ``facts``: dataset_version and rules_sha256."""

    lists: Mapping[tuple[str, str | None], CaseList]
    facts: Mapping[str, str]


@dataclass(frozen=True)
class Source:
    rules: Mapping[str, str]          # rule -> what may be wrong, for people
    key: Callable[[Metrics], tuple]          # changes when the cases may be others; quick
    load: Callable[[Metrics, str], Loaded]          # (metrics, browser tab); may calculate for minutes


def from_gt_quality(metrics: Metrics, client: str) -> Loaded:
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

    def load(self, source: str, metrics: Metrics, client: str) -> Loaded:
        """The cases as they are now; calculated when they are not here."""
        try:
            return self.kept(source, metrics)
        except ListChanged:
            key = (source, *SOURCES[source].key(metrics))          # before the calculation: a store that changes meanwhile is asked again
            got = SOURCES[source].load(metrics, client)
            with self._cache.lock:
                self._kept[key] = got
            self._cache.added(key)
            return got

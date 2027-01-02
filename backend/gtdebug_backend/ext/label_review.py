"""Extension ``label_review``: suspicions about labels are judged one by one (``label_review/``). Part of the sensor state feature: it answers only while
``sensor_state.enabled`` is on. The answers go into one file beside the settings file; labels, datasets and the store are never written.

  POST queue    {source, rule, label_kind, order: random | largest, client}
                -> the cases in order, the answers so far by case id, the summary (``core.summarise``). May calculate, like the page "GT quality"
  POST judge    {source, rule, label_kind, order, case_id, verdict, note, client} -> {case_id, answer, summary}
                verdict: label_wrong | label_fine | unsure | skipped | withdrawn (taken back: answer is null). Never calculates: 409 ``list_changed``
                when the cases are not here any more, then ask for the queue again
  POST summary  {source, client} -> the summary of every rule and kind of label
  GET  export   usage=test | train [client] -> CSV of the labels judged wrong; may calculate

The source ``missing_labels`` takes minutes and is calculated on request only:
  POST start    {source, client} -> its state: needs_two_models | calculating | ready | failed; returns at once, ask ``summary`` for the progress
  POST cancel   {source, client} -> its state
  summary       also ``state``, ``models``, ``match_again``, ``not_chosen`` and, when ready, ``about``; ``rules`` is empty until then. queue: 409 ``not_calculated`` until then.
                export: what is not calculated is "not checked now"
"""
from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from ..api.errors import BadRequest, NotFound
from ..label_review import core
from ..label_review.export import label_errors_csv
from ..label_review.sources import SOURCES, CaseLists, ListChanged, Loaded, NotCalculated
from ..label_review.store import Content, Judgements, path_beside
from ..sensor_state_view import service as SV
from ..sensor_state_view.metrics import client_of
from ..settings import registry as SETTINGS
from . import ExtResponse
from . import sensor_state as SENSOR_STATE
from ._origin import launch_gate, require_json, strict_guard

NAME = "label_review"
DESCRIPTION = "Label review: judge suspicious labels one by one, with an honest share of wrong ones"
MAX_BODY = 64 * 1024
MAX_NOTE = 500
LIST_FIELDS = {"source", "rule", "label_kind", "order", "client"}


def request_guard(app, method: str, headers) -> None:
    """Every route reads folders of this machine: loopback host, same origin, no cross-site (also for GET)."""
    strict_guard(app, headers, "the label review")


def route_guard(app, method: str, parts: list[str], headers) -> None:
    """A POST writes an answer or starts a calculation, and so may the export: only on a loopback-bound server (or where the owner allowed launching)."""
    if method in ("POST", "PUT", "DELETE"):
        require_json(headers, "the label review")
    if method in ("POST", "PUT", "DELETE") or parts == ["export"]:
        launch_gate(app, "the label review")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if not SV.enabled():
        raise NotFound("the label review belongs to the sensor state, which is switched off (setting sensor_state.enabled, or the switch in the Sensor Player)",
                       {"fix": "set sensor_state.enabled"})
    route = (method, *parts)
    if route == ("POST", "queue"):
        return queue(app, _doc(body, LIST_FIELDS))
    if route == ("POST", "judge"):
        return judge(app, _doc(body, LIST_FIELDS | {"case_id", "verdict", "note"}))
    if route == ("POST", "summary"):
        return summary(app, _doc(body, {"source", "client"}))
    if route in (("POST", "start"), ("POST", "cancel")):
        return on_request(app, parts[0], _doc(body, {"source", "client"}))
    if route == ("GET", "export"):
        return export(app, {"usage": query.get("usage") or "test", "client": query.get("client") or "export"})
    raise NotFound(f"no label_review route {method} /{'/'.join(parts)[:80]}")


def queue(app, doc: dict[str, Any]) -> dict[str, Any]:
    source, order = _source(doc), _one_of(doc, "order", core.ORDERS)
    kept = _judgements()
    loaded = _lists(app).load(source, SENSOR_STATE.metrics_of(app), client_of(doc), kept.read().answers)
    content = kept.read()          # again: loading may take minutes, and somebody may have judged meanwhile
    found = _list(loaded, source, doc)
    cases = found.cases(order)
    return {"source": source, **_about(found), "what": SOURCES[source].rules[found.rule], "order": order, "cases": [_case(n, c) for n, c in enumerate(cases, 1)],
            "answers": {c.case_id: a for c in cases if (a := _answer(c, content.answers.get(c.case_id))) is not None},
            "summary": core.summarise(found, content.answers, order), **_file(kept, content), **({"about": loaded.about} if loaded.about else {})}


def judge(app, doc: dict[str, Any]) -> dict[str, Any]:
    source, order, verdict = _source(doc), _one_of(doc, "order", core.ORDERS), _one_of(doc, "verdict", core.VERDICTS)
    client_of(doc)
    note = doc.get("note", "")
    if not isinstance(note, str) or len(note) > MAX_NOTE:
        raise BadRequest(f"note: a text of at most {MAX_NOTE} characters")
    loaded = _lists(app).kept(source, SENSOR_STATE.metrics_of(app))
    found = _list(loaded, source, doc)
    case = next((c for c in found.cases(order) if c.case_id == doc.get("case_id")), None)
    if case is None:
        raise ListChanged("This case is not in the list any more. Open the list again; your earlier answers are kept.")
    kept = _judgements()
    stored = core.order_of(kept.read().answers.get(case.case_id), order)
    record = core.make_record(case, verdict, " ".join(note.split()), stored, id=str(uuid.uuid4()), at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), facts=loaded.facts)
    answers = kept.append(record).answers
    return {"case_id": case.case_id, "answer": _answer(case, answers.get(case.case_id)), "summary": core.summarise(found, answers, order)}


def summary(app, doc: dict[str, Any]) -> dict[str, Any]:
    source, client, metrics = _source(doc), client_of(doc), SENSOR_STATE.metrics_of(app)
    kept = _judgements()
    search, more = SOURCES[source].on_request, {}
    try:
        loaded = _lists(app).load(source, metrics, client, kept.read().answers)
    except NotCalculated as e:
        loaded, more = Loaded({}, {}), dict(e.details or {})
    else:
        if search is not None:
            more = {**search.state(metrics), "state": "ready", "about": loaded.about}          # the cases are here, also when a newer search is running
    content = kept.read()
    return {"source": source, "rules": [{**_about(found), "summary": core.summarise(found, content.answers)} for found in loaded.lists.values()], **_file(kept, content), **more}


def on_request(app, what: str, doc: dict[str, Any]) -> dict[str, Any]:
    source, metrics = _source(doc), SENSOR_STATE.metrics_of(app)
    client_of(doc)
    search = SOURCES[source].on_request
    if search is None:
        raise BadRequest(f"source: {source} is calculated when its cases are opened; there is nothing to start")
    return {"source": source, **(search.start if what == "start" else search.cancel)(metrics)}


def export(app, doc: dict[str, Any]) -> ExtResponse:
    usage, client, metrics = _one_of(doc, "usage", ("test", "train")), client_of(doc), SENSOR_STATE.metrics_of(app)
    answers = _judgements().read().answers
    now: list[core.Case] = []
    unchecked: set[str] = set()
    for name in {str(a.record.get("source")) for a in answers.values() if a.verdict == "label_wrong"} & SOURCES.keys():          # the others have no line in the table
        try:
            now += [c for found in _lists(app).load(name, metrics, client, answers).lists.values() for c in (*found.draw, *found.largest)]
        except NotCalculated:
            unchecked.add(name)
    words = {(name, rule): text for name, source in SOURCES.items() for rule, text in source.rules.items()}
    return ExtResponse(200, label_errors_csv(answers, usage, now, words, frozenset(unchecked)), "text/csv; charset=utf-8")


# ------------------------------------------------------------------------------------------------ parts


def _lists(app) -> CaseLists:
    st = app.ext_state.setdefault(NAME, {})
    return st.get("lists") or st.setdefault("lists", CaseLists())        # setdefault: two first requests share one


def _judgements() -> Judgements:
    return Judgements(path_beside(SETTINGS.registry().user_path()))


def _list(loaded: Loaded, source: str, doc: dict[str, Any]) -> core.CaseList:
    rule, kind = _one_of(doc, "rule", tuple(SOURCES[source].rules)), doc.get("label_kind")
    if kind is not None and not isinstance(kind, str):
        raise BadRequest("label_kind: a text, or null for labels of unknown kind")
    found = loaded.lists.get((rule, kind))
    if found is None:
        raise ListChanged(f"The scene facts that are open now have no {kind or 'unknown'} labels. Load the page GT quality again and choose the cases there.")
    return found


def _about(found: core.CaseList) -> dict[str, Any]:
    return {"rule": found.rule, "label_kind": found.label_kind, "usage": found.usage, "unit": found.unit, "fired": found.fired, "sequences": found.sequences, "unclear": found.unclear,
            "largest_sequence_share": found.largest_sequence_share}


def _case(position: int, c: core.Case) -> dict[str, Any]:
    """No frame times (also not in ``points``): a browser cannot hold such a large number exactly. ``frame_index`` and ``object_key`` open the case; a case without a label
    has no ``object_key`` but ``boxes``, one list per box as ``about.box_columns`` says."""
    return {"position": position, "case_id": c.case_id, "recording_key": c.recording_key, "frame_index": c.frame_index, "object_key": c.object_key, "track_id": c.track_id,
            "distance_m": c.distance_m, **{k: v for k, v in c.seen.items() if k not in ("unit", "points")}, "rule_note": c.note, **({"boxes": c.boxes} if c.boxes else {})}


def _answer(case: core.Case, a: core.Answer | None) -> dict[str, Any] | None:
    """``state``: counts | changed (the label is another one since; judge again) | other_models (judged when other models were asked; judge again) | skipped."""
    state = core.state_of(case, a)
    return None if a is None or state == "open" else {"verdict": a.verdict, "note": a.note, "at": a.at, "state": state}


def _file(kept: Judgements, content: Content) -> dict[str, Any]:
    return {"file": str(kept.path), "damaged_lines": list(content.damaged_lines)}


def _source(doc: dict[str, Any]) -> str:
    return _one_of(doc, "source", tuple(SOURCES))


def _one_of(doc: dict[str, Any], key: str, allowed: tuple[str, ...]) -> str:
    v = doc.get(key)
    if not isinstance(v, str) or v not in allowed:
        raise BadRequest(f"{key}: one of {', '.join(allowed)}")
    return v


def _doc(body: bytes | None, fields: set[str]) -> dict[str, Any]:
    if body and len(body) > MAX_BODY:
        raise BadRequest("the request is too large")
    try:
        doc = json.loads(body or b"{}")
    except (ValueError, RecursionError) as e:
        raise BadRequest(f"the request is not valid JSON: {str(e)[:120]}") from e
    if not isinstance(doc, dict):
        raise BadRequest("the request must be a JSON object")
    if extra := set(doc) - fields:
        raise BadRequest(f"unknown field {min(extra)!r}")
    return doc

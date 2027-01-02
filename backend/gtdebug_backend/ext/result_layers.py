"""Extension ``result_layers``: the results of several models on one recording, merged for the Sensor Player (docs/architecture/RESULT_LAYERS.md,
section 8 is the contract of the two GET routes). Part of the sensor state feature: it answers only while ``sensor_state.enabled`` is on.

  GET  layers      recording_key                              the model results that cover the recording, with name, colour, line and role of the model
  GET  recording   recording_key, layers=id1,id2, distance    their boxes in columns, on the frames and labels of the dataset version
  GET  catalogue                                              which models were computed for which recording (``result_layers/catalogue.py``)
                                                              and what the store holds; it answers also before there are scene facts
  GET  find                                                   road, light, weather, speed and objects of every sequence (``result_layers/sequence_facts.py``)
  GET  errors      family, distance, [score]                  missed, wrong class, false boxes, recall and precision of one model in every sequence
                                                              (``result_layers/sequence_errors.py``)
  GET  versions                                               the dataset versions that differ in their data (empty for one), ``result_layers/versions.py``
  GET  changes                                                what changed between the two newest of them, in words
  POST versions/use {id}                                      every part of the tool works on this version from now on; refused while a run writes to the store
  POST display     {models: {model_key: {name, slot, line, role, about}}}    keeps the look of models (setting ``result_layers.models``); send only
                                                              what changed: the rest stays as stored, or as it was proposed
  import/...       "Add results" (``result_layers/import_job.py``): GET browse [root, rel], GET state; POST check, start, cancel
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, overload

from .. import launcher as LAUNCHER
from ..api.errors import BadRequest, NotFound
from ..result_layers import settings as DISPLAY
from ..result_layers.catalogue import catalogue
from ..result_layers.import_job import ImportJob
from ..result_layers.port import VERSION, ResultLayerProvider
from ..result_layers.sequence_errors import errors
from ..result_layers.sequence_facts import find
from ..result_layers.store_provider import StoreLayers, model_key, store_models
from ..result_layers.versions import changes, versions
from ..result_layers.versions import use as use_version
from ..sensor_state_view import results as R
from ..sensor_state_view import service as SV
from ..sensor_state_view.metrics_run import Busy
from . import sensor_state as SENSOR_STATE
from ._origin import launch_gate, require_json, strict_guard

NAME = "result_layers"
DESCRIPTION = "Result layers: the boxes of several models on one recording, merged in the Sensor Player"
MAX_BODY = 64 * 1024


def request_guard(app, method: str, headers) -> None:
    """Every route reads folders of this machine: loopback host, same origin, no cross-site (also for GET)."""
    strict_guard(app, headers, "the result layers")


def route_guard(app, method: str, parts: list[str], headers) -> None:
    """A POST changes a setting or starts an import: JSON only, and only on a loopback-bound server (or where the owner allowed launching)."""
    if method in ("POST", "PUT", "DELETE"):
        require_json(headers, "the result layers")
    if method in ("POST", "PUT", "DELETE") or parts[:2] == ["import", "browse"]:        # the folder list too, as the file browser of Run Control
        launch_gate(app, "the result layers")


def _view(app) -> SV.View:
    st = app.ext_state.setdefault(NAME, {})
    return st.get("view") or st.setdefault("view", SV.View())        # setdefault: two first requests share one


def _provider(app) -> ResultLayerProvider:
    st = app.ext_state.setdefault(NAME, {})
    return st.get("provider") or st.setdefault("provider", StoreLayers(_view(app)))


def _import(app) -> ImportJob:
    st = app.ext_state.setdefault(NAME, {})
    if "import" not in st:
        view = _view(app)
        st.setdefault("import", ImportJob(lambda: LAUNCHER.get(app).browse_roots()["roots"], view.store_root, busy=lambda: match_running(app), on_done=lambda done: _keep_look(view, done)))
    return st["import"]


def match_running(app) -> bool:
    m = app.ext_state.get(SENSOR_STATE.NAME, {}).get("metrics")
    return m is not None and m.match.state()["state"] == "running"


def _use_version(app, doc: dict[str, Any]) -> dict[str, Any]:
    """Not beside anything that writes to the store: its results would be matched with another version than the one it started on."""
    if set(doc) != {"id"} or not isinstance(doc["id"], str):
        raise BadRequest("the request is {id: dataset version}")
    with SENSOR_STATE.store_writer(app):
        if _import(app).state()["state"] == "running" or match_running(app):
            raise Busy("Results are being added to the store right now; wait for that or stop it first.")
        root = _view(app).store_root()
        if user := LAUNCHER.get(app).store_user(str(root)):
            raise Busy(f"{user} is writing to this store right now; change the version when it has finished.")
        return use_version(root, doc["id"])


def _keep_look(view: SV.View, done: dict[str, Any]) -> None:
    """The name and role of the dialog go to the model; its colour is the one it has, else the next free one."""
    run_id = str(done["run_id"])
    key = model_key({**R.manifest(view.store_root(), "run", run_id), "id": run_id})
    look = DISPLAY.displays([*store_models(view.store_root()), (key, str(done["name"]))])[key]
    DISPLAY.save({key: {"name": str(done["name"]), **({"role": done["role"]} if done.get("role") else {})}}, {key: look})


def _import_route(app, method: str, route: str, query: dict, body: bytes | None) -> dict[str, Any]:
    job = _import(app)
    if method in ("GET", "HEAD") and route == "browse":
        return job.browse(_first(query, "root"), _first(query, "rel"))
    if method in ("GET", "HEAD") and route == "state":
        return job.state()
    if method == "POST" and route == "check":
        return job.check(_doc(body))
    if method == "POST" and route == "start":
        with SENSOR_STATE.store_writer(app):                # one job at a time writes into the store: this one or "match again"
            return job.start(_doc(body))
    if method == "POST" and route == "cancel":
        return job.cancel()
    raise NotFound(f"no result_layers route {method} /import/{route[:80]}")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if not SV.enabled():
        raise NotFound("the result layers belong to the sensor state, which is switched off (setting sensor_state.enabled, or the switch in the Sensor Player)",
                       {"fix": "set sensor_state.enabled"})
    if parts[:1] == ["import"]:
        return _import_route(app, method, "/".join(parts[1:]), query, body)
    if method == "POST" and parts == ["display"]:
        doc = _doc(body)
        if set(doc) != {"models"} or not isinstance(doc["models"], dict):
            raise BadRequest("the request is {models: {model key: {name, slot, line, role, about}}}")
        try:
            proposed = DISPLAY.displays(store_models(_view(app).store_root()))
        except (BadRequest, NotFound):
            proposed = {}                                       # no store to propose a look from: the request has to say everything
        return {"models": DISPLAY.save(doc["models"], proposed)}
    if method in ("GET", "HEAD") and parts == ["catalogue"]:
        return catalogue(_view(app))
    if method in ("GET", "HEAD") and parts == ["find"]:
        return find(_view(app))
    if method in ("GET", "HEAD") and parts == ["errors"]:
        return errors(_view(app), _first(query, "family"), _number(query, "distance", 2.0), _number(query, "score", None))
    if method in ("GET", "HEAD") and parts == ["versions"]:
        return versions(_view(app))
    if method == "POST" and parts == ["versions", "use"]:
        return _use_version(app, _doc(body))
    if method in ("GET", "HEAD") and parts == ["changes"]:
        return changes(_view(app))
    if method in ("GET", "HEAD") and parts == ["layers"]:
        return layers(_provider(app), _first(query, "recording_key"))
    if method in ("GET", "HEAD") and parts == ["recording"]:
        return recording(_provider(app), _first(query, "recording_key"), _first(query, "layers"), _first(query, "distance") or "2")
    raise NotFound(f"no result_layers route {method} /{'/'.join(parts)[:80]}")


def layers(provider: ResultLayerProvider, recording_key: str) -> dict[str, Any]:
    version, rows = provider.layers(recording_key)
    look = DISPLAY.displays([*provider.models(), *((r.model_key, r.run_name) for r in rows)])
    return {"version": VERSION, "recording_key": recording_key, "dataset_version": version,
            "layers": [{**asdict(r), **look[r.model_key], "distances": list(r.distances)} for r in rows]}


def recording(provider: ResultLayerProvider, recording_key: str, ids: str, distance: str) -> dict[str, Any]:
    try:
        metres = float(distance)
    except ValueError:
        raise BadRequest("distance is a number (metres)") from None
    m = provider.recording(recording_key, [x for x in ids.split(",") if x], metres)
    return {"version": VERSION, "recording_key": recording_key, "distance": metres, "frames": m.frames, "labels": m.labels,
            "layers": {k: {"evaluated": v.evaluated, "boxes": v.boxes, "label_state": {"supported": v.label_supported, "why": v.label_why}} for k, v in m.layers.items()},
            "truncated": m.truncated}


def _doc(body: bytes | None) -> dict[str, Any]:
    if body and len(body) > MAX_BODY:
        raise BadRequest("the request is too large")
    try:
        doc = json.loads(body or b"{}")
    except ValueError as e:
        raise BadRequest(f"the request is not valid JSON: {str(e)[:120]}") from e
    if not isinstance(doc, dict):
        raise BadRequest("the request must be a JSON object")
    return doc


@overload
def _number(q: dict, k: str, default: float) -> float: ...
@overload
def _number(q: dict, k: str, default: None) -> float | None: ...
def _number(q: dict, k: str, default: float | None) -> float | None:
    text = _first(q, k)
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        raise BadRequest(f"{k} is a number") from None


def _first(q: dict, k: str) -> str:
    x = q.get(k)
    if isinstance(x, list):
        x = x[-1] if x else None
    return "" if x is None else str(x)

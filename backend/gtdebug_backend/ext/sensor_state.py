"""Extension ``sensor_state``: the stored facts of every labelled object (table, one object, one frame, a whole recording for playback) and
the link between a sequence of a run and a recording of the store. Off unless the setting ``sensor_state.enabled`` is on (card S4.1,
design/SCENE_VIEW.md). The original images and points are not served here: the dataset is a run (``sensor_state_view/runs.py``).

Folders come from the settings; the browser sends keys (version, recording_key, frame_key, object_key), never a path.
Facts (GET, nothing is written):
  (root)                      {enabled, settings, store, dataset, help}    always answers, also when the feature is off
  versions                    dataset versions of the store (default: newest complete)
  recordings   [version]      recordings with their frame / object counts
  columns      [version]      every column with group, type, unit, meaning, unknown share, reason column; default columns
  values       [version], column                       the most frequent values of a text or whole-number column (filter menus)
  frame        [version], recording_key, frame_key   all facts of all objects of one recording frame
  bundle       [version], recording_key, cols=a,b     a few columns of every object row of a recording (<= 32 columns, <= 50000 rows), for playback
  lookup       object_key | recording_key + (frame_key | frame_time_ns[, tolerance_ms]) + track_id   both ways of the player link
  rows         [version, cols=a,b, f=col:op:value (repeated), sort, dir, offset, limit]   one page of the table
  object       version, object_key [recording_key]     all facts of one object, by group, with the reason of every unknown value
  link         run, seq [version]    the recording of a run's sequence, its frames by index, the ego path; {ok: false, reason} when it cannot be matched

Metrics for a selection (``sensor_state_view/metrics.py``); POST takes JSON, and only from this computer (``route_guard``), because it starts a
process or writes a file:
  metrics                     runs and match sets of the store, whether the module is there
  metrics/queries             the query files of commands/queries;  POST {name, text, title, purpose, by, overwrite} saves one there
  metrics/box  run_id, recording_key, prediction_key      one predicted box, for the player
  metrics/match               state of the matching;  POST {match_set_id | run_id, evaluation_range?, to_compare?} starts it, POST metrics/match/cancel stops it
  POST metrics/run            {text, runs: [match set, match set?], score, distance, any_class, by, list, label_kind, client} -> {answer, seconds, cached, synthetic}
  POST metrics/columns        {runs, client}: the facts a condition may use (scene | both | label)
  POST metrics/weakspots      {runs: [match set, match set?], kind, top, label_kind, score, distance, client} -> {answer, seconds, cached, synthetic}: the weak spot finder
  POST metrics/why            {text, runs: [match set, match set?], kind, score, distance, label_kind, list, client} -> {answer, seconds, cached, synthetic}: why objects are missed and boxes are false, by cause
  POST metrics/turning        {runs: [match set], label_kind, client} -> {answer, seconds, cached, synthetic}: do the boxes lag while our car turns
  POST metrics/scenarios      {runs: [1 to 4 match sets], where: [condition], split, edges, label_kind, at: own | equal, case: {run, band} | null, client}
                              -> {answer, seconds, cached, synthetic}: how well the models follow the objects of one driving situation (split and edges: metrics_scenarios.py)
  POST metrics/gt_quality     {client} -> {answer, seconds, cached}: is the ground truth itself right (labels that contradict themselves, their time); needs no run
  POST metrics/report         {run: match set, baseline: match set | "", sensor_set, client} -> {html, markdown, name, seconds, cached}: one page about a run; nothing is written
  POST metrics/cancel         {client}: stops the calculation of this browser tab
  metrics/sets                the sensor sets, the set of every run and where it came from (the module's command ``sets list``), and whether the
                              store holds the part tables (``parts`` False: an old store, every answer is "as built")
  POST metrics/sets/assign    {run_id, set}: the run uses this set from now on (an entry of the store's catalog; the run does not change); the answer is
                              the new list. Same guards and the same writer lock as match and import.
  POST metrics/run, weakspots, why also take ``sensor_set`` (a name; empty = the set of the run itself)
"""
from __future__ import annotations

import json
import threading

from ..api.errors import BadRequest, NotFound
from ..sensor_state_view import metrics as M
from ..sensor_state_view import service as SV
from ..sensor_state_view import sets as SETS
from ..sensor_state_view.metrics_run import Busy
from ._origin import launch_gate, require_json, strict_guard

NAME = "sensor_state"
MULTI = ("f",)      # query keys that arrive as a list when repeated (one f= per filter); see server._extension
DESCRIPTION = "Sensor state: the stored facts of every labelled object, for the Sensor Player, and the link from a run to its recording"
_STATE_KEY = "sensor_state_view"


def request_guard(app, method: str, headers) -> None:
    """Every route reads folders of this machine: loopback host, same origin, no cross-site (also for GET)."""
    strict_guard(app, headers, "the sensor state view")


def route_guard(app, method: str, parts: list[str], headers) -> None:
    """A POST starts a process or writes a query file: JSON only, and only on a loopback-bound server (or where the owner allowed launching)."""
    if method in ("POST", "PUT", "DELETE"):
        require_json(headers, "the sensor state metrics")
        launch_gate(app, "the sensor state metrics")


def metrics_of(app) -> M.Metrics:
    """The one metrics runner of this server with its kept answers; the label review asks it too."""
    st = app.ext_state.setdefault(NAME, {})
    m = st.get("metrics")
    if m is None:
        m = st.setdefault("metrics", M.Metrics(_view(app).store_root))        # setdefault: two first requests share one
    return m


def store_writer(app) -> threading.Lock:
    """Held while a job that writes into the store is started (match again, the import of result layers), so that only one of them runs."""
    return app.ext_state.setdefault("sensor_state_writer", threading.Lock())


def _match_again(app, m: M.Metrics, doc: dict) -> dict:
    with store_writer(app):
        job = app.ext_state.get("result_layers", {}).get("import")
        if job is not None and job.state()["state"] == "running":
            raise Busy("Results are being added to the store right now; wait for that or stop it first.")
        return m.match_again(doc)


def _sets(app) -> SETS.Sets:
    st = app.ext_state.setdefault(NAME, {})
    return st.get("sets") or st.setdefault("sets", SETS.Sets())


def _assign(app, m: M.Metrics, doc: dict) -> dict:
    """Change the set of a run. Writes one catalog entry, so it takes the writer lock and waits for neither a match nor an import."""
    with store_writer(app):
        job = app.ext_state.get("result_layers", {}).get("import")
        if job is not None and job.state()["state"] == "running":
            raise Busy("Results are being added to the store right now; wait for that or stop it first.")
        if m.match.state()["state"] == "running":
            raise Busy("A matching is running right now; wait for it or stop it first.")
        return _sets(app).assign(m._root(), doc)


def _view(app) -> SV.View:
    st = app.ext_state.setdefault(NAME, {})
    v = st.get(_STATE_KEY)
    if v is None:
        v = st[_STATE_KEY] = SV.View()
    return v


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method == "POST" and parts[:1] == ["metrics"]:
        return _metrics_post(app, parts[1:], body)
    if method not in ("GET", "HEAD"):
        raise NotFound(f"no sensor_state route {method} /{'/'.join(parts)} (read only)")
    on = SV.enabled()
    if not parts:
        base = {"name": NAME, "description": DESCRIPTION, "enabled": on, "routes": ["versions", "recordings", "columns", "rows", "values", "frame", "bundle", "lookup", "object", "link", "metrics"] if on else []}
        return {**base, **(_view(app).status() if on else {"settings": SV.settings_doc(), "help": SV.BUILD_HELP})}
    _require_on()
    if parts[0] == "metrics":
        return _metrics_get(app, parts[1:], query)
    v = _view(app)
    route = parts[0] if len(parts) == 1 else ""
    if route == "versions":
        return v.versions()
    if route == "recordings":
        return v.recordings(_first(query, "version"))
    if route == "columns":
        return v.columns(_first(query, "version"))
    if route == "rows":
        return v.rows(query)
    if route == "values":
        return v.values(query)
    if route == "frame":
        return v.frame_facts(query)
    if route == "bundle":
        return v.bundle(query)
    if route == "lookup":
        return v.lookup(query)
    if route == "object":
        return v.object(query)
    if route == "link":
        run, seq = _first(query, "run"), _first(query, "seq")
        if not run or not seq:
            raise BadRequest("run and seq are required")
        return v.link(app.store.get(run), seq, _first(query, "version"))
    raise NotFound(f"no sensor_state route {method} /{'/'.join(parts)}")


def _require_on() -> None:
    if not SV.enabled():
        raise NotFound("sensor_state is switched off (setting sensor_state.enabled, or the switch in the Sensor Player)")


def _metrics_get(app, parts: list[str], query: dict):
    m = metrics_of(app)
    if not parts:
        return m.overview()
    if parts == ["queries"]:
        return M.queries()
    if parts == ["match"]:
        return m.match.state()
    if parts == ["sets"]:
        return _sets(app).listing(m._root())
    if parts == ["box"]:
        return m.box(*(_first(query, k) or "" for k in ("run_id", "recording_key", "prediction_key")))
    raise NotFound(f"no sensor_state route GET /metrics/{'/'.join(parts)}")


def _metrics_post(app, parts: list[str], body: bytes | None):
    _require_on()
    try:
        doc = json.loads(body or b"{}")
    except ValueError as e:
        raise BadRequest(f"the request is not valid JSON: {str(e)[:120]}") from e
    if not isinstance(doc, dict):
        raise BadRequest("the request must be a JSON object")
    m = metrics_of(app)
    fn = {"run": m.run, "columns": m.columns, "weakspots": m.weakspots, "why": m.why, "turning": m.turning, "scenarios": m.scenarios, "gt_quality": m.gt_quality, "report": m.report, "cancel": m.cancel, "queries": M.save_query, "match": lambda doc: _match_again(app, m, doc),
          "match/cancel": lambda _doc: m.match.cancel(), "sets/assign": lambda doc: _assign(app, m, doc)}.get("/".join(parts))
    if fn is None:
        raise NotFound(f"no sensor_state route POST /metrics/{'/'.join(parts)}")
    return fn(doc)


def _first(q: dict, k: str) -> str | None:
    x = q.get(k)
    if isinstance(x, list):
        x = x[-1] if x else None
    return str(x) if x else None

"""Extension ``sensor_state``: the stored facts of every labelled object (table, one object, one frame, a whole recording for playback) and
the link between a sequence of a run and a recording of the store. Off unless the setting ``sensor_state.enabled`` is on (card S4.1,
design/SCENE_VIEW.md). The original images and points are not served here: the dataset is a run (``sensor_state_view/runs.py``).

GET only. Folders come from the settings; the browser sends keys (version, recording_key, frame_key, object_key), never a path.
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
"""
from __future__ import annotations

from ..api.errors import BadRequest, NotFound
from ..sensor_state_view import service as SV
from ._origin import strict_guard

NAME = "sensor_state"
MULTI = ("f",)      # query keys that arrive as a list when repeated (one f= per filter); see server._extension
DESCRIPTION = "Sensor state: the stored facts of every labelled object, for the Sensor Player, and the link from a run to its recording"
_STATE_KEY = "sensor_state_view"


def request_guard(app, method: str, headers) -> None:
    """Every route reads folders of this machine: loopback host, same origin, no cross-site (also for GET)."""
    strict_guard(app, headers, "the sensor state view")


def _view(app) -> SV.View:
    st = app.ext_state.setdefault(NAME, {})
    v = st.get(_STATE_KEY)
    if v is None:
        v = st[_STATE_KEY] = SV.View()
    return v


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise NotFound(f"no sensor_state route {method} /{'/'.join(parts)} (read only)")
    on = SV.enabled()
    if not parts:
        base = {"name": NAME, "description": DESCRIPTION, "enabled": on, "routes": ["versions", "recordings", "columns", "rows", "values", "frame", "bundle", "lookup", "object", "link"] if on else []}
        return {**base, **(_view(app).status() if on else {"settings": SV.settings_doc(), "help": SV.BUILD_HELP})}
    if not on:
        raise NotFound("sensor_state is switched off (setting sensor_state.enabled, or the switch in the Sensor Player)")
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


def _first(q: dict, k: str) -> str | None:
    x = q.get(k)
    if isinstance(x, list):
        x = x[-1] if x else None
    return str(x) if x else None

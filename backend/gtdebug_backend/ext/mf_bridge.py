"""Extension 'mf_bridge': download an Azure ML run's checkpoint and composed config with the user's Model Forensic (MF), then use them in
Run Control (decision 0010). Optional: without an MF folder (or with ``mf.enabled`` off) the routes that need MF answer 404 and the tab stays
hidden. MF is only ever started as ``<mf> download <run> --profile checkpoint_only|configs --yes`` in a separate process.

Routes (/api/x/mf_bridge/...):
  GET   status                    {enabled, found, available, runnable, path, source, reason, version, command, cache_dir, orphan, ...}; always 200
  POST  downloads                 {run_id, profile: checkpoint_only | configs | both} -> the job. 403 unless the server is loopback-bound (or
                                  GTWB_ALLOW_LAUNCH=1) and the body is JSON (every POST here has that rule); 400 on a bad run id; 409 while another download runs
  GET   downloads                 the jobs, newest first                       (works while a job exists, also when MF is no longer found)
  GET   downloads/{id}?tail=N     one job: state queued | running | done | failed | cancelled | timeout, step, elapsed_s, summary, result, log tail
  POST  downloads/{id}/cancel     stop the process tree                        (same)
  POST  downloads/kill_orphan     kill a download left behind by an earlier, killed backend (pid file in artifacts/mf_bridge; only a process
                                  whose recorded start time matches is ever killed)
  GET   runs                      the runs with a download manifest in MF's folder, with their checkpoint and composed configs
  GET   resolve?run=<ws:run id>   {run, checkpoint, configs}, every path verified to exist inside MF's download folder; 404 when not downloaded
When MF becomes unavailable (switched off, folder gone) every running download is cancelled. No download outlives the backend (atexit, also on SIGTERM: server.py turns it into a normal exit).
"""
from __future__ import annotations

import atexit
import json
import os

from ..mf_bridge import discovery as D
from ..mf_bridge import runner as RN
from ..mf_bridge import runs as R
from ..store import BadRequest, NotFound, StoreError
from ._origin import launch_gate, require_json, same_origin_guard

NAME = "mf_bridge"
DESCRIPTION = "Model Forensic bridge: download a run's checkpoint and composed config with the user's Model Forensic tool, use them for a recompute (optional add-on)"
MAX_TAIL = 400
SUBJECT = "the Model Forensic bridge"


class Conflict(StoreError):
    status = 409
    code = "conflict"


def _q1(q: dict, k: str, default: str = "") -> str:
    v = q.get(k)
    if isinstance(v, list):
        v = v[-1] if v else None
    return default if v is None else str(v)


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise BadRequest(f"body is not JSON: {e!s:.200}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _runner(app) -> RN.Runner:
    st = app.ext_state.setdefault(NAME, {})
    if "runner" not in st:
        r = RN.Runner(os.path.join(app.workspace_root, "artifacts", "mf_bridge"))
        st["runner"] = r
        atexit.register(r.shutdown)       # no download process outlives the backend
    return st["runner"]


def _bridge(app) -> D.Bridge:
    """Discovery now; when MF is no longer available the running downloads are cancelled."""
    b = D.discover(D.load_config(), app.workspace_root)
    if not b.available:
        st = app.ext_state.get(NAME) or {}
        if st.get("runner") is not None:
            st["runner"].cancel_all()
    return b


def _need(app) -> D.Bridge:
    b = _bridge(app)
    if not b.available:
        raise NotFound(f"Model Forensic not found: {b.reason}")
    return b


def request_guard(app, method: str, headers) -> None:
    """POST routes: another origin is refused (ext/_origin.py) and the body must be JSON."""
    same_origin_guard(app, method, headers, SUBJECT)
    if method == "POST":
        require_json(headers, SUBJECT)


def route_guard(app, method: str, parts: list[str], headers) -> None:
    """Every POST of this extension (start, cancel, kill_orphan) needs the launch gate: loopback bind or GTWB_ALLOW_LAUNCH=1."""
    if method == "POST":
        launch_gate(app, SUBJECT)


def _job(app, job_id: str):
    j = _runner(app).get(job_id)
    if j is None:
        raise NotFound(f"no download job {job_id!r}")
    return j


def _tail(q: dict) -> int:
    try:
        return max(0, min(MAX_TAIL, int(_q1(q, "tail", str(RN.TAIL_DEFAULT)))))
    except ValueError:
        raise BadRequest("tail must be an integer") from None


def _start(app, body: dict) -> dict:
    b = _need(app)
    try:
        return _runner(app).start(b, str(body.get("run_id", "")), str(body.get("profile", "both"))).public()
    except RN.Busy as e:
        raise Conflict(str(e)) from None
    except ValueError as e:
        raise BadRequest(str(e)) from None


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    read = method in ("GET", "HEAD")
    if not parts and read:
        return {"name": NAME, "description": DESCRIPTION,
                "routes": ["status", "downloads (POST)", "downloads", "downloads/{id}", "downloads/{id}/cancel (POST)", "downloads/kill_orphan (POST)",
                           "runs", "resolve?run="]}
    if parts == ["status"] and read:
        r = _runner(app)
        return {**_bridge(app).public(), "orphan": r.orphan(), "orphan_unverified": r.unverified}
    if parts == ["downloads"]:
        if method == "POST":
            return _start(app, _body(body))
        if read:
            _bridge(app)                                  # cancels the jobs when MF went away; listing them still works
            return {"jobs": _runner(app).snapshot()}
    elif parts == ["downloads", "kill_orphan"] and method == "POST":
        try:
            return _runner(app).kill_orphan()
        except LookupError as e:
            raise NotFound(str(e)) from None
        except RuntimeError as e:
            raise Conflict(str(e)) from None
    elif len(parts) == 2 and parts[0] == "downloads" and read:
        _bridge(app)
        return _job(app, parts[1]).public(_tail(query))
    elif len(parts) == 3 and parts[0] == "downloads" and parts[2] == "cancel" and method == "POST":
        _job(app, parts[1])
        job = _runner(app).cancel(parts[1])
        return job.public(_tail(query)) if job else {}
    elif parts == ["runs"] and read:
        b = _need(app)
        return {"cache_dir": b.cache_dir, "runs": R.list_runs(b.cache_dir)}
    elif parts == ["resolve"] and read:
        b = _need(app)
        try:
            return R.resolve(b.cache_dir, _q1(query, "run"))
        except R.NotDownloaded as e:
            raise NotFound(str(e)) from None
        except ValueError as e:
            raise BadRequest(str(e)) from None
    raise NotFound(f"no mf_bridge route {method} /{'/'.join(parts)}")

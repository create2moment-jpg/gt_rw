"""HTTP glue of the background job layer: the ``wait`` parameter, 202 answers, and the summary / tracks routes of
server.py (the explain and insights extensions call :func:`run_job` directly).

Contract of a job-backed route (GET or POST):
  - a finished result (RAM or the persistent tier) is returned at once (200, the usual body);
  - else the job is started (or joined) and the request waits at most ``wait`` seconds (query ``wait=`` or body
    ``"wait"``; default ``jobs.wait_s``, capped by ``jobs.max_wait_s`` and by the request's own guard deadline);
    done in time -> 200 with the result, else **202** with ``{"status": "pending", "job": {...}}`` (id, state,
    progress done / total chunks and sequences, eta, ``status_url``, ``cancel_url``). The caller polls
    ``GET /api/x/jobs/{id}`` until ``state`` is final and repeats the original request (then 200, served from RAM);
  - ``force=1`` recomputes (studies: body ``"force": true``);
  - a job that failed while the request waited -> 500 ``job_failed`` with the job status in ``details``.
"""
from __future__ import annotations

import json
from typing import Any

from ..store import BadRequest
from .core import Job, Spec, _setting, manager

WAIT_S = 2.0
MAX_WAIT_S = 600.0
DEADLINE_MARGIN_S = 2.0


class Pending(Exception):
    """Raised by :func:`run_job` when the job is still running; the route answers 202 with :meth:`payload`."""

    status = 202

    def __init__(self, job: Job) -> None:
        super().__init__(f"job {job.id} {job.state}")
        self.job = job
        from . import resume
        resume.note(job)   # a restart replays this request, so the job continues from its persisted chunks

    def payload(self) -> dict:
        j = self.job.public()
        p = j["progress"]
        return {"status": "pending", "job": j, "retry_after_s": 1,
                "message": f"{j['kind']} is computed in the background ({j['state']}, {p['done']}/{p['total']} chunks); "
                           f"poll {j['status_url']} and repeat this request when it is done"}

    def body(self) -> bytes:
        return json.dumps(self.payload(), separators=(",", ":")).encode("utf-8")


def _num(v: Any, what: str) -> float | None:
    if v in (None, ""):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{what} must be a number of seconds, got {v!r}") from None
    if f != f or f < 0:
        raise BadRequest(f"{what} must be >= 0")
    return f


def wait_seconds(q: dict | None, body: dict | None = None) -> float:
    """The bounded wait of a request: ``wait`` (query or body) or ``jobs.wait_s``, at most ``jobs.max_wait_s`` and
    at most the request's remaining guard deadline minus a margin (never a 504 because of the wait)."""
    v = _num((q or {}).get("wait"), "wait")
    if v is None and body:
        v = _num(body.get("wait"), "wait")
    if v is None:
        v = float(_setting("jobs.wait_s", WAIT_S))
    v = min(v, float(_setting("jobs.max_wait_s", MAX_WAIT_S)))
    from ..guard import current
    tok = current()
    if tok is not None and tok.deadline is not None:
        v = min(v, max(0.0, tok.deadline - tok.clock() - DEADLINE_MARGIN_S))
    return max(0.0, v)


def force_flag(q: dict | None, body: dict | None = None) -> bool:
    v = (q or {}).get("force")
    if v in (None, "") and body:
        v = body.get("force")
    return v is True or str(v).lower() in ("1", "true", "yes")


def run_job(spec: Spec, q: dict | None = None, body: dict | None = None, force: bool | None = None
            ) -> tuple[Any, dict]:
    """(value, {"tier": ram | disk | job, "job": id | None}); raises :class:`Pending` when not done in time."""
    from ..guard import checkpoint
    out = manager().serve(spec, wait_seconds(q, body), force_flag(q, body) if force is None else force,
                          checkpoint=checkpoint)
    if not out.done:
        assert out.job is not None
        raise Pending(out.job)
    return out.value, {"tier": out.tier, "job": out.job.id if out.job is not None else None}


def respond(spec: Spec, q: dict) -> tuple[int, Any]:
    """(status, body) for a core route: 200 + value or 202 + job status."""
    try:
        value, _info = run_job(spec, q)
    except Pending as p:
        return 202, p.payload()
    return 200, value


def summary_response(app: Any, run: Any, q: dict) -> tuple[int, Any]:
    """GET /api/runs/{run}/summary."""
    from ..analysis import params_from_query
    from ..det3d_jobs import SummarySpec
    return respond(SummarySpec(run, params_from_query(q, run=run.key)), q)


def tracks_response(app: Any, run: Any, seq: str, q: dict) -> tuple[int, Any]:
    """GET /api/runs/{run}/tracks/{seq} (models without temporal memory answer at once, as before)."""
    from ..analysis import params_from_query
    from ..det3d_jobs import TracksSpec
    from ..tracks import tracks_payload
    p = params_from_query(q, run=run.key)
    if not run.temporal:
        return 200, tracks_payload(run, seq, p)
    return respond(TracksSpec(run, seq, p), q)

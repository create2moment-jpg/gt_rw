"""Extension 'jobs': status and cancel of the background jobs of sequence-wide results (W32 item 3, gtdebug_backend/jobs).

Routes (/api/x/jobs/...):
  GET              ""                 {jobs: [status, newest first], manager: {concurrent, running, stats},
                                      provider_errors: {module: why its job kinds are missing}}
  GET              {id}               one job: state queued | running | done | failed | cancelled, progress
                                      {done, total, unit, fraction, sequences_done, sequences_total, resumed,
                                      computed, paused}, eta_s, error, status_url, cancel_url
  POST             {id}/cancel        cancel (finished chunks stay persisted; the same request later resumes)
  DELETE           {id}               same as cancel
Job-backed routes (answer 202 + a job status while computing): /api/runs/{run}/summary, /api/runs/{run}/tracks/{seq},
/api/x/explain/runs/{run}/signatures | fp-clusters | frames/{seq}/{i}/signature | similar, POST /api/x/insights/run.
"""
from __future__ import annotations

from ..jobs import manager, registry
from ..store import BadRequest, NotFound

registry.load()      # imports the kind providers: their persistence producers are registered at start-up

NAME = "jobs"
DESCRIPTION = "Background jobs of sequence-wide results (summary, tracks, FP signatures / clusters, studies): " \
              "progress, cancel"


def _job(job_id: str):
    j = manager().get(job_id)
    if j is None:
        raise NotFound(f"no job {job_id!r} (finished jobs are kept for a while; repeat the original request)")
    return j


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    m = manager()
    if method in ("GET", "HEAD"):
        if not parts:
            return {"name": NAME, "description": DESCRIPTION, "jobs": m.list(), "manager": m.status(),
                    "provider_errors": registry.errors()}
        if len(parts) == 1:
            return _job(parts[0]).public()
        raise NotFound(f"no jobs route GET /{'/'.join(parts)}")
    if (method == "POST" and len(parts) == 2 and parts[1] == "cancel") or (method == "DELETE" and len(parts) == 1):
        j = _job(parts[0])
        m.cancel(j.id)
        return j.public()
    raise BadRequest(f"{method} not allowed on /api/x/jobs/{'/'.join(parts)}")

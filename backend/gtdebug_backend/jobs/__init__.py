"""Background jobs for sequence-wide results (W32 item 3): run summary, tracks, explain FP signatures / clusters and
studies never run inside an HTTP request against its deadline any more.

    from gtdebug_backend.jobs import manager, http as JH
    value, info = JH.run_job(SummarySpec(run, p), query)     # 200 value, or raises JH.Pending (-> 202 + job status)

Model: a job is (kind, run, params) with a content key (input hash + params + code version, resources/persist.py).
It runs in a daemon thread (``jobs.concurrent`` at once), split into units (chunks of at most ``jobs.chunk_frames``
frames per sequence; one unit per study), computed in batches on the process pool (parallel.py) when CPU-bound.
Every finished chunk is written to the derived tier at once, so a cancelled job or a restarted server continues
where it stopped; the merged result is persisted too, so a second request after a restart is a disk read.
Progress (done / total chunks and sequences, eta), cancel (``POST /api/x/jobs/{id}/cancel``) and status
(``GET /api/x/jobs/{id}``) are served by ext/jobs.py; the HTTP contract is in jobs/http.py.

Modules: core.py (Spec, Job, JobManager), registry.py (the kinds, by contribution: det3d_jobs.py, aeb/job.py), kinds.py (old names), http.py (wait / 202 glue).
"""
from __future__ import annotations

from .core import FINAL, STATES, Job, JobFailed, JobManager, Outcome, Spec, Unit, manager, set_manager

__all__ = ["FINAL", "STATES", "Job", "JobFailed", "JobManager", "Outcome", "Spec", "Unit", "manager", "set_manager"]

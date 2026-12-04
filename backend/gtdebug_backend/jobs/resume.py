"""Background jobs survive a restart (W32 item 3, open point "no automatic resume at startup").

A job computes its result in chunks and persists every finished chunk; a restart used to lose only the *running*
job (nobody asked for it again, so nothing resumed until a tab requested the same result). Now:

1. While a request is handled, the server notes it (``begin`` / ``set_body``: method, path with query, body).
2. When that request answers 202 because a job is still computing (``jobs.http.Pending``), the request is recorded
   in ``<workspace>/artifacts/jobs/open/<job key>.json`` (``note``).
3. When the job reaches a final state (done, failed, cancelled by the user) the record is removed (``drop``,
   called by ``JobManager``). A job that was still running when the server stopped keeps its record.
4. At start-up (``resume_soon``) the recorded requests are sent again to this server (localhost, ``wait=0``), so
   the owning route rebuilds exactly the same job, which then resumes from its persisted chunks.

Records older than ``MAX_AGE_S`` and more than ``MAX_RESUME`` are dropped. Nothing here ever raises into a request.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from typing import Any

MAX_AGE_S = 7 * 24 * 3600
MAX_RESUME = 20
_local = threading.local()
_dir_lock = threading.Lock()
_open_dir: str | None = None


def configure(workspace_root: str | None) -> str | None:
    """Where open-job records live (``<workspace>/artifacts/jobs/open``); None disables the feature."""
    global _open_dir
    _open_dir = os.path.join(workspace_root, "artifacts", "jobs", "open") if workspace_root else None
    return _open_dir


def begin(method: str, path: str) -> None:
    _local.req = {"method": method, "path": path, "body": None}


def set_body(body: bytes) -> None:
    req = getattr(_local, "req", None)
    if req is not None:
        req["body"] = body.decode("utf-8", "replace") if body else None


def end() -> None:
    _local.req = None


def _file(key: str) -> str | None:
    if not _open_dir:
        return None
    return os.path.join(_open_dir, hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".json")


def note(job: Any) -> None:
    """The current request answered 202 for ``job``: remember it until the job ends."""
    req = getattr(_local, "req", None)
    path = _file(getattr(job.spec, "key", "") or "")
    if req is None or path is None or not req["path"].startswith("/api/"):
        return
    rec = {"job_key": job.spec.key, "kind": job.kind, "method": req["method"], "path": req["path"],
           "body": req["body"], "recorded": time.time()}
    with contextlib.suppress(OSError), _dir_lock:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        os.replace(tmp, path)


def drop(key: str) -> None:
    """The job reached a final state: forget its request."""
    path = _file(key)
    if path:
        with contextlib.suppress(OSError):
            os.remove(path)


def pending() -> list[dict]:
    """Recorded requests (newest first), stale ones removed."""
    if not _open_dir or not os.path.isdir(_open_dir):
        return []
    out = []
    now = time.time()
    for fn in os.listdir(_open_dir):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(_open_dir, fn)
        try:
            with open(p, encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            with contextlib.suppress(OSError):
                os.remove(p)
            continue
        if now - float(rec.get("recorded", 0)) > MAX_AGE_S or rec.get("method") not in ("GET", "POST"):
            with contextlib.suppress(OSError):
                os.remove(p)
            continue
        rec["_file"] = p
        out.append(rec)
    out.sort(key=lambda r: -float(r.get("recorded", 0)))
    for rec in out[MAX_RESUME:]:
        with contextlib.suppress(OSError):
            os.remove(rec["_file"])
    return out[:MAX_RESUME]


def _with_wait0(path: str) -> str:
    """The replayed request starts the job and returns at once (``wait=0``), without ``force`` (a forced job would
    recompute everything instead of continuing from its persisted chunks)."""
    base, _, query = path.partition("?")
    parts = [p for p in query.split("&") if p and not p.startswith(("wait=", "force="))]
    return base + "?" + "&".join([*parts, "wait=0"])


def resume_now(host: str, port: int, timeout: float = 30.0) -> list[dict]:
    """Send every recorded request to the server on ``host:port``; returns [{path, status | error}]."""
    import http.client

    done = []
    for rec in pending():
        path = _with_wait0(rec["path"])
        try:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
            body = rec.get("body")
            headers = {"Connection": "close"}   # one request; no keep-alive socket left for the server to wait on
            if body is not None:
                headers["Content-Type"] = "application/json"
            conn.request(rec["method"], path, body=body.encode("utf-8") if body is not None else None, headers=headers)
            st = conn.getresponse().status
            conn.close()
            done.append({"path": path, "status": st})
            if st not in (200, 202):   # the run / route is gone: do not try again on every start
                drop(rec["job_key"])
        except OSError as e:
            done.append({"path": path, "error": f"{type(e).__name__}: {e}"})
    return done


def resume_soon(host: str, port: int, delay_s: float = 1.0, log: Any = None) -> None:
    """In a thread, after the server is listening: replay the recorded job requests."""
    def go() -> None:
        time.sleep(delay_s)
        res = resume_now("127.0.0.1" if host in ("0.0.0.0", "", "::") else host, port)
        if res and log is not None:
            ok = sum(1 for r in res if r.get("status") in (200, 202))
            log(f"resumed {ok} of {len(res)} background job(s) from before the restart")

    threading.Thread(target=go, name="jobs-resume", daemon=True).start()

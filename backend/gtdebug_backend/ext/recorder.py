"""Recorder extension: flight-recorder events, windows, per-trigger stats and the live tail (W22, schema 1.4).

Routes (GET, under /api/x/recorder/; docs/architecture/RECORDER_PATCHES_DESIGN.md section 1):
  ""                                   this route list
  runs                                 every run with manifest mtime, frame / event counts (change detection)
  runs/{run}                           recorder block (without windows), events-file state, trigger descriptions
  runs/{run}/events                    [trigger=a,b  seq  from  to  limit  offset] events.jsonl, filtered
  runs/{run}/windows                   persisted windows (manifest) or windows derived from the events (pre/post)
  runs/{run}/stats                     per trigger: count, frames, windows, value min/median/max, threshold, rate;
                                       frame levels (full / background / dropped), coverage
  runs/{run}/levels                    per sequence [[index, full | background]] for the written frames
  runs/{run}/tail                      [since=<frame counter> events_since=<event counter>] new frames and events of
                                       a run that is still being written (frame files after the last manifest flush
                                       are picked up), current windows
A run without recorder data answers with available: false and empty lists; the tail works for every run.
"""
from __future__ import annotations

import os

from .. import recorder as R
from ..store import BadRequest, NotFound, StoreError

NAME = "recorder"
DESCRIPTION = "Flight recorder: trigger events, windows around them, per-trigger stats, live tail of a run being written"
ROUTES = [line.strip() for line in __doc__.split("\n") if line.strip().startswith(("runs", '""'))]


def _flat(q: dict) -> dict:
    return {k: (v[-1] if isinstance(v, list) and v else v) for k, v in (q or {}).items()}


def _int(v, what: str, lo: int = 0, hi: int = 10**9, default=None):
    if v in (None, ""):
        return default
    try:
        x = int(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{what} must be an integer, got {v!r}") from None
    if not lo <= x <= hi:
        raise BadRequest(f"{what} must be in [{lo}, {hi}]")
    return x


def _runs(app) -> list[dict]:
    out = []
    for k in app.store.run_keys():
        try:
            run = app.store.get(k)
        except StoreError as e:
            out.append({"run_id": k, "error": e.message})
            continue
        p = R.events_path(run)
        try:
            st = os.stat(p)
            ev = {"events_size": st.st_size, "events_mtime": st.st_mtime}
        except OSError:
            ev = {"events_size": None, "events_mtime": None}
        out.append({"run_id": k, "manifest_mtime": run.mtime, "num_frames": run.num_frames(),
                    "recorder": R.recorder_block(run) is not None, **ev})
    return out


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/recorder")
    if not parts:
        return {"name": NAME, "description": DESCRIPTION, "routes": ROUTES, "triggers": R.KNOWN_TRIGGERS}
    q = _flat(query)
    if parts == ["runs"]:
        return {"runs": _runs(app)}
    if parts[0] == "runs" and len(parts) in (2, 3):
        run = app.store.get(parts[1])
        what = parts[2] if len(parts) == 3 else None
        if what is None:
            return R.info(run)
        if what == "events":
            ev = R.load_events(run)
            trig = [t for t in (q.get("trigger") or "").split(",") if t.strip()] or None
            seq = q.get("seq") or None
            if seq and seq not in run.seq_frames:
                raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
            rows = R.filter_events(ev["events"], trig, seq, _int(q.get("from"), "from"), _int(q.get("to"), "to"))
            off = _int(q.get("offset"), "offset", default=0)
            lim = _int(q.get("limit"), "limit", 1, 100000, default=5000)
            counts: dict[str, int] = {}
            for e in ev["events"]:
                counts[e["trigger"]] = counts.get(e["trigger"], 0) + 1
            return {"run": run.key, "available": bool(R.recorder_block(run)) or ev["present"],
                    "total": len(ev["events"]), "matched": len(rows), "offset": off,
                    "events": [R.public_event(e) for e in rows[off:off + lim]], "trigger_counts": counts,
                    "partial_tail": ev["partial_tail"], "problems": ev["problems"]}
        if what == "windows":
            W = R.windows(run)
            return {"run": run.key, "available": W["source"] != "none" or bool(R.recorder_block(run)), **W}
        if what == "stats":
            return R.stats(run)
        if what == "levels":
            W = R.windows(run)
            return {"run": run.key, "levels": R.frame_levels(run, W["windows"]),
                    "available": bool(R.recorder_block(run)) or R.load_events(run)["present"]}
        if what == "tail":
            since = _int(q.get("since"), "since", default=0)
            es = _int(q.get("events_since"), "events_since", default=0)
            mx = _int(q.get("max"), "max", 1, 20000, default=5000)
            return R.tail(run, since, es, mx)
    raise NotFound(f"no recorder route /api/x/recorder/{'/'.join(parts)}")

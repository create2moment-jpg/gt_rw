"""Extension 'aeb_review': the review view of AEB events across nights (aeb/review_store.py, ADR 0007 addendum).

A separate extension on purpose: the AEB report / screening routes (ext 'aeb') and this review store do not depend on each
other, so either can fail or be switched off without touching the other. Routes (/api/x/aeb_review/...):
  GET  events[?<facet>=a,b  (verdict=unreviewed: no verdict yet)&<col>__min=&<col>__max=&q=&sort=&desc=0|1&limit=&offset=]   filtered, sorted, paged event rows
  GET  keys[?same filters]            every event key of the filtered table in display order (keyboard next / previous)
  GET  facets[?same filters]          value counts per facet (night, batch, run, stage, triage, class, suppressor, MI, verdict)
                                      and the cause breakdown; each facet is counted with the OTHER facets' filters (drill-down)
  GET  nights[?profile=<key8>&include_coarse=1]        per night (one profile, default the latest ingest): known-negative hours / km, activations and the false-activation rate; batches
  GET  export[?same filters]          the filtered table as CSV
  POST verdict                        {key, verdict?: real|false|unsure|"", note?}  -> the updated row (persisted in SQLite)
  GET  clips/<run>/<event dir>/<clip.html|thumb.jpg|thumb.png|clip.json>   a clip file; only from <aeb root>/clips, only these names
The aeb root is ``<artifacts>/aeb`` (next to the runs folder; ``GTDEBUG_AEB_ROOT`` overrides). The database is created by the
ingest (tools/aeb/aeb_report.py --review); a GET on a missing database answers empty, it never creates one. Every answer
carries the surrogate label. Python stdlib only.
"""
from __future__ import annotations

import json
import os
import sqlite3
from urllib.parse import unquote

from ..aeb import review_store as RS
from ..aeb.model import SURROGATE_LABEL
from ..store import BadRequest, NotFound, safe_join
from . import ExtResponse
from ._origin import same_origin_guard

NAME = "aeb_review"
DESCRIPTION = "AEB review: events across nights from a local SQLite store, clips, verdicts and notes"
CLIP_FILES = {"clip.html": "text/html; charset=utf-8", "clip.json": "application/json", "thumb.jpg": "image/jpeg",
              "thumb.jpeg": "image/jpeg", "thumb.png": "image/png"}
RESERVED = {"q", "sort", "desc", "limit", "offset"}
MAX_BODY_KEYS = 8


def aeb_root(app) -> str:
    return os.environ.get("GTDEBUG_AEB_ROOT") or os.path.join(os.path.dirname(app.store.runs_dir), "aeb")


def _q1(query: dict, k: str, default: str = "") -> str:
    v = query.get(k)
    if isinstance(v, list):
        v = v[-1] if v else None
    return default if v is None else str(v)


def _filters(query: dict) -> dict:
    out: dict = {}
    for k, v in query.items():
        if k in RESERVED:
            continue
        vals = [x for item in (v if isinstance(v, list) else [v]) for x in str(item).split(",") if x != ""]
        if k == "verdict":
            vals = ["" if x == "unreviewed" else x for x in vals]      # the token of "no verdict yet"
            if v:
                out[k] = vals or [""]
        elif vals:
            out[k] = vals if "__" not in k else vals[-1]
    return out


def _db(app, create: bool = False):
    path = os.path.join(aeb_root(app), "review.sqlite")
    if not create and not os.path.isfile(path):
        return None
    try:
        return RS.ReviewStore(path)
    except (RS.StoreError, OSError, sqlite3.Error) as e:
        raise BadRequest(str(e)) from e


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except RS.StoreError as e:
        raise BadRequest(str(e)) from e


def _list_args(query: dict) -> dict:
    try:
        return {"text": _q1(query, "q"), "sort": _q1(query, "sort", "night"), "desc": _q1(query, "desc", "1") != "0"}
    except ValueError as e:
        raise BadRequest(str(e)) from e


def _int(query: dict, k: str, default: int) -> int:
    try:
        return int(_q1(query, k, str(default)))
    except ValueError:
        raise BadRequest(f"{k} must be an integer") from None


def _clip_file(app, parts: list[str]) -> ExtResponse:
    rel = "/".join(unquote(p) for p in parts)
    name = rel.rsplit("/", 1)[-1]
    if name not in CLIP_FILES:
        raise NotFound(f"no clip file {name!r}")
    root = os.path.join(aeb_root(app), "clips")
    path = safe_join(root, rel)                  # raises Forbidden for '..', absolute paths and links out of the root
    if not os.path.isfile(path):
        raise NotFound(f"no clip file {rel!r}")
    with open(path, "rb") as fh:
        return ExtResponse(200, fh.read(), CLIP_FILES[name])


def _public(row: dict) -> dict:
    return row                                     # paths in rows are relative to <aeb root>/clips: nothing absolute leaves


def request_guard(app, method: str, headers) -> None:
    """POST routes only: a browser request from another origin is refused (ext/_origin.py)."""
    same_origin_guard(app, method, headers, "AEB review")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    p0 = parts[0] if parts else ""
    if method in ("GET", "HEAD"):
        if not parts:
            return {"name": NAME, "description": DESCRIPTION, "label": SURROGATE_LABEL,
                    "routes": ["events", "keys", "facets", "nights", "export", "clips/<run>/<dir>/<file>", "verdict (POST)"]}
        if p0 == "clips":
            return _clip_file(app, parts[1:])
        if p0 not in ("events", "keys", "facets", "nights", "export"):
            raise NotFound(f"no aeb_review route GET /{'/'.join(parts)}")
        db = _db(app)
        if db is None:
            empty = {"events": {"total": 0, "rows": []}, "keys": {"keys": []}, "facets": {"facets": {}, "causes": []},
                     "nights": {"nights": [], "batches": []}}
            if p0 == "export":
                return ExtResponse(200, b"", "text/csv; charset=utf-8")
            return {"label": SURROGATE_LABEL, "store": False, **empty[p0]}
        with db:
            f, a = _filters(query), _list_args(query)
            if p0 == "events":
                r = _guard(db.query, f, limit=_int(query, "limit", 100), offset=_int(query, "offset", 0), **a)
                return {"label": SURROGATE_LABEL, "store": True, "total": r["total"], "rows": [_public(x) for x in r["rows"]]}
            if p0 == "keys":
                return {"label": SURROGATE_LABEL, "store": True, "keys": _guard(db.keys, f, **a)}
            if p0 == "facets":
                return {"label": SURROGATE_LABEL, "store": True, "facets": _guard(db.facets, f, text=a["text"]),
                        "causes": _guard(db.cause_counts, f, text=a["text"])}
            if p0 == "nights":
                return {"label": SURROGATE_LABEL, "store": True, "nights": _guard(db.per_night, _q1(query, "profile", "") or None, _q1(query, "include_coarse", "") == "1"),
                        "profiles": db.profiles(), "profile_key8": _q1(query, "profile", "") or None, "batches": db.batches()}
            return ExtResponse(200, _guard(db.export_csv, f, **a), "text/csv; charset=utf-8")
    if method == "POST" and parts == ["verdict"]:
        try:
            b = json.loads((body or b"{}").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise BadRequest(f"body is not JSON: {e}") from e
        if not isinstance(b, dict) or not isinstance(b.get("key"), str) or len(b) > MAX_BODY_KEYS:
            raise BadRequest("body must be an object with a string 'key' (and verdict and / or note)")
        for k in ("verdict", "note"):
            if k in b and b[k] is not None and not isinstance(b[k], str):
                raise BadRequest(f"{k} must be a string")
        db = _db(app)
        if db is None:
            raise NotFound("no review store yet (run tools/aeb/aeb_report.py --review)")
        with db:
            try:
                return {"label": SURROGATE_LABEL, "row": _public(_guard(db.set_review, b["key"], b.get("verdict"), b.get("note")))}
            except KeyError:
                raise NotFound(f"no event {b['key']!r}") from None
    raise NotFound(f"no aeb_review route {method} /{'/'.join(parts)}")

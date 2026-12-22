"""Which model results exist for which recordings (the list behind "pick a sequence, then choose the models to compare"). Read only.

    catalogue(view: View, displays=DISPLAY.displays) -> dict          one answer for the whole store, cached until the catalog folder changes

    {"version": 1, "dataset_version": D,
     "models": [{"id":        match set id of the newest usable match set of the model (= the layer id of the ``layers`` route), or the run id when
                              the run is not matched yet,
                 "run_id", "model_key", "name", "role", "slot", "line",          name / colour / line / role as ``settings.displays`` gives them
                 "state": "ready" | "not_matched",      not_matched: imported, but no match set on this dataset version: listed, cannot be compared
                 "note": text or null,                  e.g. "not matched yet", "newer sequences are not matched yet"
                 "n_recordings": int,                   recordings the model evaluated (ready: with a linked frame; not_matched: stored per run)
                 "synthetic": bool,
                 "distances": [m, ...],                 the distances the match set has (empty when not matched)
                 "release_limit": number | null,        the one score limit shown first; per-class release scores are NOT used here
                 "release_limit_per_class": bool,       true when the match set has per-class limits and only one number is given in release_limit
                 "meta": {"model_family", "config_name", "checkpoint_sha256" (12 characters), "change_note", "created_utc", "source_kind",
                          "lowest_score", "max_boxes", "sensors", "training_step", "training_data"}     a missing value is null = "not recorded"
                }],
     "recordings": [{"recording_key", "frames": int | null, "labelled": bool, "layers": {model id: evaluated frames}}]}   only ready models in ``layers``

    One query per model on its ``run_frame`` files (grouped by recording), never one per recording: 1000 recordings x 10 models are 10 queries.
    Only what the player shows already: recording keys and counts, no names, places or paths. Stdlib and the store reader only.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from ..api.errors import BadRequest, NotFound
from ..sensor_state_view import results as R
from ..sensor_state_view.catalog import _file_entries, _stamp
from ..sensor_state_view.safepath import inside
from ..sensor_state_view.service import View
from ..sensor_state_view.state import StateReader
from . import settings as DISPLAY
from .port import VERSION
from .store_provider import StoreLayers, model_key, store_models

MAX_TEXT = 200
SHORT_SHA = 12
_CACHE_SIZE = 3
_lock = threading.Lock()
_cache: dict[tuple, tuple[dict[str, Any], list[tuple[str, str]]]] = {}      # the answer, and the models of the store the colours are proposed over
_EVALUATED = ("SELECT recording_key, count(*) FROM read_parquet(?, union_by_name = true) "
              "WHERE frame_key IS NOT NULL AND link_status <> 'no_frame' GROUP BY recording_key")
Displays = Callable[[list[tuple[str, str]]], dict[str, dict[str, Any]]]


def _text(v: Any) -> str | None:
    """A short printable text, None when not recorded. Lists (sensors) are joined."""
    if isinstance(v, list | tuple):
        v = ", ".join(str(x) for x in v if x is not None and str(x).strip())
    if v is None or isinstance(v, bool | dict):
        return None
    s = "".join(c for c in str(v) if c.isprintable()).strip()
    return s[:MAX_TEXT] or None


def _number(v: Any) -> float | int | None:
    return v if isinstance(v, int | float) and not isinstance(v, bool) and v == v else None


def meta_of(run: dict[str, Any]) -> dict[str, Any]:
    """What the run manifest holds about the model. A value that is not there is None, never a guess from the name."""
    sha = _text(run.get("checkpoint_sha256"))
    limits = run.get("limits") if isinstance(run.get("limits"), dict) else {}
    model = run.get("model") if isinstance(run.get("model"), dict) else {}
    return {"model_family": _text(run.get("model_family")), "config_name": _text(run.get("config_name")),
            "checkpoint_sha256": sha[:SHORT_SHA] if sha else None, "change_note": _text(run.get("change_note")),
            "created_utc": _text(run.get("created_utc")), "source_kind": _text(run.get("source_kind")),
            "lowest_score": _number(limits.get("score_min")), "max_boxes": _number(limits.get("max_boxes")),
            "sensors": _text(run.get("sensors") if run.get("sensors") is not None else model.get("sensors")),
            "training_step": _text(run.get("training_step") if run.get("training_step") is not None else model.get("training_step")),
            "training_data": _text(run.get("training_data") if run.get("training_data") is not None else model.get("training_data"))}


def _paths(root: Any, manifest: dict[str, Any], table: str) -> list[str]:
    files = manifest.get("files")
    entry = files.get(table) if isinstance(files, dict) else None
    paths = [inside(root, rel) for _k, rel, _n in _file_entries(entry or {})]
    return [p.as_posix() for p in paths if p.is_file()]


def _per_recording(reader: StateReader, group: Any) -> dict[str, int]:
    """Rows per recording of a table group: the stored counts, else one grouped query (compacted copies hold several recordings per file)."""
    if group is None:
        return {}
    known = {k: v for k, v in group.rows.items() if k}
    if known and "" not in group.rows and sum(known.values()) > 0:
        return known
    files = [p.as_posix() for p in group.all_files()]
    if not files:
        return {}
    rows = StoreLayers._sql(reader, "SELECT recording_key, count(*) FROM read_parquet(?, union_by_name = true) GROUP BY recording_key", [files])
    return {str(k): int(n) for k, n in rows if k}


def _chain(runs: dict[str, dict[str, Any]], rid: str) -> set[str]:
    """The run and every run it was appended from (``appended_from``, followed down the chain)."""
    seen: set[str] = set()
    todo = [rid]
    while todo:
        cur = todo.pop()
        if cur in seen or cur not in runs:
            continue
        seen.add(cur)
        todo.extend(str(x) for x in runs[cur].get("appended_from") or [] if isinstance(x, str))
    return seen


def _models(reader: StateReader) -> list[dict[str, Any]]:
    """One row per model: the newest run of an append chain (an earlier run that a later one names in ``appended_from`` is superseded and not listed),
    with the usable match set of its chain on this dataset version that is nearest to it (of the same run the newest one; as ``StoreLayers._sets``), else "not matched". Oldest first."""
    root = reader.v.root
    runs: dict[str, dict[str, Any]] = {}
    for e in R._entries(root, "run"):
        try:
            runs[e["id"]] = {**R.manifest(root, "run", e["id"]), "id": e["id"]}
        except (BadRequest, NotFound):
            continue                                    # a damaged run hides only itself
    superseded = {x for r in runs.values() for x in r.get("appended_from") or [] if isinstance(x, str)}
    heads: dict[str, str] = {}                          # run family -> newest head (entries are oldest first)
    for rid, run in runs.items():
        if rid not in superseded:
            heads[str(run.get("run_family_id") or rid)] = rid
    sets: list[tuple[dict[str, Any], dict[str, Any]]] = []       # usable match sets, newest first
    for e in reversed(R._entries(root, "match")):
        if e.get("dataset_version") != reader.v.id:
            continue
        try:
            match = {**R.manifest(root, "match", e["id"]), "id": e["id"]}
            if _paths(root, match, "run_frame") and any(isinstance(r, dict) and r.get("same_class") for r in (match.get("rules") or {}).values()):
                sets.append((match, runs.get(str(match.get("run_id") or ""), {})))
        except (BadRequest, NotFound, AttributeError):
            continue
    age = {rid: n for n, rid in enumerate(runs)}
    out: list[dict[str, Any]] = []
    for head_id in heads.values():
        chain = _chain(runs, head_id)
        near = [(m, r) for m, r in sets if r and r["id"] in chain]
        got = max(near, key=lambda x: age[x[1]["id"]]) if near else None        # the first of equal ones: the newest set
        if got is None:
            out.append({"run": runs[head_id], "match": None, "newer": False})
        else:
            out.append({"run": runs[head_id], "match": got[0], "match_run": got[1], "newer": got[1]["id"] != head_id})
    return out


def _release(match: dict[str, Any], run: dict[str, Any]) -> tuple[float | None, bool]:
    """The one score limit shown first (the strict rule's, never below the stored lowest score) and whether the rule has per-class limits."""
    rules = {k: r for k, r in (match.get("rules") or {}).items() if isinstance(r, dict) and r.get("same_class")}
    if not rules:
        return None, False
    strict = rules.get("strict") or rules[sorted(rules)[0]]
    floor = R.lowest_score(run) or 0.0
    base = _number(strict.get("score_min"))
    return (max(floor, float(base)) if base is not None else None), bool(strict.get("by_class"))


def build(reader: StateReader, displays: Displays = DISPLAY.displays) -> dict[str, Any]:
    root = reader.v.root
    rows = _models(reader)
    look = displays([*store_models(root), *((model_key(r["run"]), str(r["run"].get("run_name") or r["run"]["id"][:12])) for r in rows)])
    frame_group = reader._frame_group()
    frames, objects = _per_recording(reader, frame_group), _per_recording(reader, reader.base)
    models: list[dict[str, Any]] = []
    evaluated: dict[str, dict[str, int]] = {}
    for r in rows:
        run, match = r["run"], r["match"]
        key = model_key(run)
        base = {"run_id": run["id"], "model_key": key, **look[key], "synthetic": run.get("source_kind") == "synthetic", "meta": meta_of(run)}
        base.pop("saved", None)
        if match is None:
            n = _number((run.get("recordings") or {}).get("n")) if isinstance(run.get("recordings"), dict) else None
            models.append({"id": run["id"], "state": "not_matched", "note": "not matched yet", "n_recordings": int(n or 0), "distances": [],
                           "release_limit": None, "release_limit_per_class": False, **base})
            continue
        got = {str(k): int(n) for k, n in StoreLayers._sql(reader, _EVALUATED, [_paths(root, match, "run_frame")]) if k}
        evaluated[match["id"]] = got
        limit, per_class = _release(match, r.get("match_run") or run)
        models.append({"id": match["id"], "state": "ready", "note": "newer sequences are not matched yet" if r["newer"] else None,
                       "n_recordings": sum(1 for n in got.values() if n > 0), "distances": R.distances(match), "release_limit": limit,
                       "release_limit_per_class": per_class, **base})
    keys = sorted(set(frames) | set(objects))
    recs = [{"recording_key": k, "frames": frames.get(k), "labelled": objects.get(k, 0) > 0,
             "layers": {m: n[k] for m, n in evaluated.items() if n.get(k, 0) > 0}} for k in keys]
    return {"version": VERSION, "dataset_version": reader.v.id, "models": models, "recordings": recs}


def catalogue(view: View, displays: Displays = DISPLAY.displays) -> dict[str, Any]:
    """The answer described in the header. The models' look (colour, role) is read every time (it is cheap and the owner can change it);
    the store scan is kept until the catalog folder changes."""
    reader = view.reader(None)
    key = (str(reader.v.root), reader.v.id, _stamp(reader.v.root))
    with _lock:
        hit = _cache.get(key)
    if hit is None:
        got = build(reader, displays)
        with _lock:
            _cache[key] = (got, store_models(reader.v.root))
            while len(_cache) > _CACHE_SIZE:
                _cache.pop(next(iter(_cache)))
        return got
    doc, known = hit
    look = displays([*known, *((m["model_key"], m["name"]) for m in doc["models"])])
    return {**doc, "models": [{**m, **{k: v for k, v in look[m["model_key"]].items() if k != "saved"}} for m in doc["models"]]}


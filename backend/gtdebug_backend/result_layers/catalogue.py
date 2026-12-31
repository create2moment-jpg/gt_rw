"""Which model results exist for which recordings, and what the results store holds (the list behind "pick a sequence, then choose the models
to compare", and the card "Results store" of the Storage tab; docs/architecture/STORAGE.md). Read only.

    catalogue(view: View, displays=DISPLAY.displays) -> dict          one answer for the whole store, cached until the catalog folder changes

    {"version": 1, "dataset_version": D or null (no scene facts yet),
     "models": [{"id":        match set id of the newest usable match set of the import (= the layer id of the ``layers`` route), or the run id when
                              the run is not matched yet,
                 "run_id", "model_key", "name", "role", "slot", "line", "about",   the look of the model as ``settings.displays`` gives it
                 "state": "ready" | "not_matched",      not_matched: imported, but no match set on this dataset version: listed, cannot be compared
                 "note": text or null,                  e.g. "not matched yet", "newer sequences are not matched yet"
                 "n_recordings": int,                   recordings the model evaluated (ready: with a linked frame; not_matched: stored per run)
                 "imported": int | null,                recordings of the import ("boxes for N sequences")
                 "waiting": int,                        recordings of the import that are in the scene facts and not matched yet (matching helps)
                 "not_in_facts": int,                   recordings of the import that the scene facts do not have (matching does not help)
                 "bytes", "matching_bytes": int,        size of its boxes and of its matching, from the manifests
                 "family", "limits",                    the run family and the limits the boxes were saved with
                 "synthetic": bool,
                 "matched_version": id or null,         the dataset version of the match set, or, when it is not matched on this one, of its newest match set
                 "distances": [m, ...],                 the distances the match set has (empty when not matched)
                 "release_limit": number | null,        the one score limit shown first; per-class release scores are NOT used here
                 "release_limit_per_class": bool,       true when the match set has per-class limits and only one number is given in release_limit
                 "meta": {"model_family", "config_name", "checkpoint_sha256" (12 characters), "change_note", "created_utc", "source_kind",
                          "lowest_score", "max_boxes", "sensors", "training_step", "training_data",
                          "training_run", "checkpoint_name", "tags", "remark" (noted beside the run, ``labels.py``), "other_file": bool}     a missing value is null = "not recorded"
                }],
     "recordings": [{"recording_key", "frames": int | null, "labelled": bool, "layers": {model id: evaluated frames},      only ready models in ``layers``
                     "waiting": [model id, ...],        only when there are some: the boxes are imported, but not matched yet
                     "replaced": [model id, ...],       only when there are some: matched too, but a newer import of the same family counts here
                     "words": [...], "labelled_s", "labelled_frames"}],      road type, time of day, weather (``sequence_words.py``), when known
     "words": "ready" | "reading" | "failed" | "none",  reading: ask again in a moment, the words are not there yet
     "store": {"name", "path", "rehearsal": bool, "changed_utc", "dataset_folder": bool,
               "facts": {"id", "created_utc", "dataset_name", "recordings", "frames", "bytes", "complete"} | null,
               "bytes": {"boxes", "matching"}}}         what the listed imports use; a file that serves two of them counts once

    One row per import: the newest run of an append chain. Everything but the words comes from the catalog and the manifests: no data file is opened,
    and a manifest is read once per id. Only what the player shows already: recording keys and counts, no names or places of recordings.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound
from ..guard.singleflight import SingleFlight
from ..resources.registry import MappingCache
from ..sensor_state_view import results as R
from ..sensor_state_view.catalog import _stamp, changed_ns, check_layout, default_version, nothing_left_out
from ..sensor_state_view.linked import facts_root, is_linked
from ..sensor_state_view.service import View, settings_doc
from . import labels as LABELS
from . import settings as DISPLAY
from .port import VERSION
from .sequence_words import Words
from .store_provider import family_of, model_key, store_models

MAX_TEXT = 200
SHORT_SHA = 12
BOX_TABLES = ("prediction", "prediction_frame")
_CACHE_SIZE = 3
_lock = threading.RLock()
_flights = SingleFlight(timeout_s=120.0)
_cache: dict[tuple, tuple[dict[str, Any], list[tuple[str, str]], dict[str, Any]]] = {}      # the answer, the models of the store (colours are proposed over them), what the words need
_reg = MappingCache("result_layers.catalogue", _cache, max_items=_CACHE_SIZE, lock=_lock)
_words = Words()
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


def _rows_per(files: R.Parts, table: str) -> dict[str, int]:
    return {rk: sum(p.rows for p in ps) for rk, ps in files.get(table, {}).items() if rk}


def _sizes(files: R.Parts, tables: Iterable[str] | None = None) -> dict[str, int]:
    """file -> bytes, each file once."""
    return {p.file: p.bytes for t in (files if tables is None else tables) for ps in files.get(t, {}).values() for p in ps}


def _count(manifest: dict[str, Any]) -> int | None:
    recs = manifest.get("recordings")
    n = _number(recs.get("n")) if isinstance(recs, dict) else None
    return None if n is None else int(n)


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


def _models(root: Path, version: str | None) -> list[dict[str, Any]]:
    """One row per import: the newest run of an append chain (an earlier run that a later one names in ``appended_from`` is superseded and not listed),
    with the usable match set of its chain on this dataset version that is nearest to it (of the same run the newest one; as ``StoreLayers._sets``), else "not matched". Oldest first."""
    catalog = R._catalog(root)
    run_entries = {e["id"]: e for e in R._entries(root, "run", catalog)}
    runs: dict[str, dict[str, Any]] = {}
    for rid, e in run_entries.items():
        try:
            runs[rid] = R.brief(root, e, "run")
        except (BadRequest, NotFound):
            continue                                    # a damaged run hides only itself
    said = LABELS.notes(catalog, runs)
    superseded = {x for r in runs.values() for x in r.get("appended_from") or [] if isinstance(x, str)}
    before: dict[str, str] = {}                         # run -> the dataset version of its newest match set, whichever that is
    sets: list[tuple[dict[str, Any], dict[str, Any]]] = []       # match sets on this dataset version, newest first
    for e in reversed(R._entries(root, "match", catalog)):
        if isinstance(e.get("dataset_version"), str):
            before.setdefault(str(e.get("run_id")), e["dataset_version"])
        if version is None or e.get("dataset_version") != version:
            continue
        try:
            match = R.brief(root, e, "match")
            if str(match.get("run_id") or "") in runs and any(isinstance(r, dict) and r.get("same_class") for r in (match.get("rules") or {}).values()):
                sets.append((match, e))
        except (BadRequest, NotFound, AttributeError):
            continue
    age = {rid: n for n, rid in enumerate(runs)}
    out: list[dict[str, Any]] = []
    taken: set[str] = set()                             # a match set belongs to one row, also when two chains began with the same run
    for rid in reversed([r for r in runs if r not in superseded]):
        chain = _chain(runs, rid)
        row: dict[str, Any] = {"run": runs[rid], "said": said[rid], "entry": run_entries[rid], "match": None, "newer": False,
                               "matched_version": next((before[r] for r in sorted(chain, key=lambda r: -age[r]) if r in before), None)}
        for match, e in sorted((s for s in sets if str(s[0]["run_id"]) in chain and s[0]["id"] not in taken), key=lambda s: -age[str(s[0]["run_id"])]):
            try:
                files = R.parts(root, e, "match")
            except (BadRequest, NotFound):
                continue
            if files.get("run_frame"):                  # the first of equal ones: the newest set
                taken.add(match["id"])
                row.update(matched_version=version, match=match, files=files, match_run=runs[str(match["run_id"])], order=age[str(match["run_id"])], newer=str(match["run_id"]) != rid)
                break
        out.append(row)
    return out[::-1]


def _release(match: dict[str, Any], run: dict[str, Any]) -> tuple[float | None, bool]:
    """The one score limit shown first (the strict rule's, never below the stored lowest score) and whether the rule has per-class limits."""
    rules = {k: r for k, r in (match.get("rules") or {}).items() if isinstance(r, dict) and r.get("same_class")}
    if not rules:
        return None, False
    strict = rules.get("strict") or rules[sorted(rules)[0]]
    floor = R.lowest_score(run) or 0.0
    base = _number(strict.get("score_min"))
    return (max(floor, float(base)) if base is not None else None), bool(strict.get("by_class"))


def _facts(root: Path, version: str | None) -> tuple[dict[str, Any] | None, R.Parts, dict[str, dict[str, Any]]]:
    """(what is told about the scene facts, their files, group -> columns) of the version the tool uses."""
    e = next((x for x in R._entries(root, "dataset") if x["id"] == version), None)
    if e is None:
        return None, {}, {}
    files = R.parts(root, e, "dataset")
    # the manifest without its file lists still has to say which columns a group has: they decide what may be asked
    told = R._summary(root, e, "dataset", lambda m: {"complete": nothing_left_out(m), "columns": {g: x.get("columns") or {} for g, x in (m.get("files") or {}).items()
                                                                                                   if isinstance(x, dict)}}, "groups")
    m = R.brief(root, e, "dataset")
    n = _count(m)
    doc = {"id": e["id"], "created_utc": _text(m.get("created_utc")), "dataset_name": _text(m.get("dataset_name")),
           "recordings": n if n is not None else len(files.get("recording") or files.get("frame") or {}), "frames": sum(_rows_per(files, "frame").values()) or None,
           "bytes": sum(_sizes(files).values()), "complete": told["complete"]}
    return doc, files, told["columns"]


def build(root: Path, displays: Displays = DISPLAY.displays) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the answer without the words, what is needed to read the words)."""
    check_layout(root)
    version = default_version(root)
    facts, files, columns = _facts(root, version)
    rows = _models(root, version)
    look = displays([*store_models(root), *((model_key(r["run"]), str(r["run"].get("run_name") or r["run"]["id"][:12])) for r in rows)])
    models: list[dict[str, Any]] = []
    evaluated: dict[tuple[str, str], tuple[int, str, int]] = {}         # (family, recording) -> (order of the run, layer, frames)
    waiting: dict[str, list[str]] = {}
    covered: dict[str, list[str]] = {}                                  # recording -> every import that is matched there
    frames, objects = _rows_per(files, "frame"), _rows_per(files, "object")
    known = set(frames) | set(objects)
    boxes: dict[str, int] = {}
    matching: dict[str, int] = {}
    for r in rows:
        run, match = r["run"], r["match"]
        key, family = model_key(run), family_of(run)
        try:
            own = R.parts(root, r["entry"], "run")
        except (BadRequest, NotFound):
            continue
        size = _sizes(own, BOX_TABLES)
        mine = {rk for rk in own.get("prediction_frame") or own.get("prediction") or {} if rk}
        boxes.update(size)
        base = {"run_id": run["id"], "model_key": key, **look[key], "synthetic": run.get("source_kind") == "synthetic", "meta": {**meta_of(run), **r["said"]},
                "family": family, "imported": _count(run), "not_in_facts": len(mine - known), "matched_version": r["matched_version"], "bytes": sum(size.values()), "matching_bytes": 0,
                "limits": {k: v for k, v in (run.get("limits") or {}).items() if v is not None}}
        base.pop("saved", None)
        if match is None:
            models.append({"id": run["id"], "state": "not_matched", "note": "not matched yet", "n_recordings": _count(run) or 0, "distances": [],
                           "release_limit": None, "release_limit_per_class": False, **base})
            got: dict[str, int] = {}
        else:
            got = {rk: sum(p.linked for p in ps) for rk, ps in r["files"]["run_frame"].items() if rk}
            for rk, n in got.items():
                if n <= 0:
                    continue
                covered.setdefault(rk, []).append(match["id"])
                if r["order"] >= evaluated.get((family, rk), (-1, "", 0))[0]:            # of a run family the newest run counts, as in the ``layers`` route
                    evaluated[(family, rk)] = (r["order"], match["id"], n)
            used = _sizes(r["files"])
            matching.update(used)
            limit, per_class = _release(match, r["match_run"])
            models.append({"id": match["id"], "state": "ready", "note": "newer sequences are not matched yet" if r["newer"] else None,
                           "n_recordings": sum(1 for n in got.values() if n > 0), "distances": R.distances(match), "release_limit": limit,
                           "release_limit_per_class": per_class, **base, "matching_bytes": sum(used.values())})
        late = (mine & known) - set(got)
        models[-1]["waiting"] = len(late)
        for rk in late:
            waiting.setdefault(rk, []).append(models[-1]["id"])
    layers: dict[str, dict[str, int]] = {}
    for (_family, rk), (_order, layer, n) in evaluated.items():
        layers.setdefault(rk, {})[layer] = n
    replaced = {rk: old for rk, ids in covered.items() if (old := [i for i in ids if i not in layers.get(rk, {})])}
    recs = [{"recording_key": k, "frames": frames.get(k), "labelled": objects.get(k, 0) > 0, "layers": layers.get(k, {}),
             **({"waiting": waiting[k]} if k in waiting else {}),
             **({"replaced": replaced[k]} if k in replaced else {})} for k in sorted(known)]
    changed = changed_ns(root)
    store = {"name": root.name, "path": str(root), "rehearsal": root.name.lower().endswith("_rehearsal"),
             "changed_utc": datetime.fromtimestamp(changed / 1e9, UTC).isoformat(timespec="seconds") if changed else None,
             "facts": facts, "bytes": {"boxes": sum(boxes.values()), "matching": sum(matching.values())},
             **({"facts_path": str(facts_root(root))} if is_linked(root) else {})}
    return ({"version": VERSION, "dataset_version": version, "models": models, "recordings": recs, "store": store},
            {"version": version, "files": {t: files[t] for t in ("recording", "frame_scene") if t in files}, "columns": columns})


def facts_of(root: Path) -> tuple[str | None, R.Parts, dict[str, dict[str, Any]]]:
    """(dataset version, its files, group -> columns) of the scene facts the tool uses; the version is None when there are none."""
    check_layout(root)
    version = default_version(root)
    _doc, files, columns = _facts(root, version)
    return version, files, columns


def catalogue(view: View, displays: Displays = DISPLAY.displays) -> dict[str, Any]:
    """The answer described in the header. The models' look (colour, role, about) is read every time (it is cheap and the owner can change it);
    the rest is kept until the catalog folder changes."""
    root = view.store_root()
    key = (str(root), _stamp(root))
    with _lock:
        hit = _cache.get(key)
    _reg.touch(hit is not None)
    if hit is None:
        def make() -> tuple[dict[str, Any], list[tuple[str, str]], dict[str, Any]]:
            doc, ask = build(root, displays)
            got = (doc, store_models(root), ask)
            with _lock:
                _cache[key] = got
            _reg.added(key)
            return got
        hit = _flights.do(key, make)
    doc, known, ask = hit
    look = displays([*known, *((m["model_key"], m["name"]) for m in doc["models"])])
    out = {**doc, "models": [{**m, **{k: v for k, v in look[m["model_key"]].items() if k != "saved"}} for m in doc["models"]],
           "store": {**doc["store"], "dataset_folder": bool(settings_doc()["dataset_folder"].strip())}, "words": "none"}
    if ask["version"] is not None:
        words, out["words"] = _words.get(root, ask["version"], ask["files"], ask["columns"])
        if words:
            out["recordings"] = [{**r, **words.get(r["recording_key"], {})} for r in doc["recordings"]]
    return out

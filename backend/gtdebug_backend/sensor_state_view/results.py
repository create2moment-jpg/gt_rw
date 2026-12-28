"""Runs and match sets of a store (which model results there are, how they were matched) and one predicted box. Read only."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from ..api.errors import BadRequest, NotFound
from ..resources.registry import MappingCache
from . import linked as LK
from .catalog import ID_RE, _file_entries, _read_json
from .safepath import inside, safe_rel

DISTANCES = (0.5, 1.0, 2.0, 4.0)       # the match distances the metrics look at
BOX = {"prediction_key": "prediction_key", "class": "pred_class", "score": "score", "x_m": "pred_x_m", "y_m": "pred_y_m", "z_m": "pred_z_m",
       "length_m": "pred_length_m", "width_m": "pred_width_m", "height_m": "pred_height_m", "yaw_deg": "pred_yaw_deg"}


def _catalog(root: Path) -> list[dict[str, Any]]:
    """Every readable catalog entry, oldest first (the order of the module: the file names begin with the time). One read of the
    catalog; callers that need several kinds take them from this one list."""
    out = []
    for p in sorted((root / "catalog").glob("*.json")):
        try:
            e = _read_json(p)
        except (BadRequest, NotFound):
            continue
        if isinstance(e.get("id"), str) and ID_RE.match(e["id"]):
            out.append(e)
    return out


def _entries(root: Path, kind: str, catalog: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Catalog entries of one kind, oldest first; ``catalog`` is a list already read by ``_catalog``. The scene facts
    of a results folder are entries of the store it is linked to."""
    if kind == "dataset" and catalog is None:
        root = LK.facts_root(root)
    found = [e for e in (_catalog(root) if catalog is None else catalog) if e.get("kind") == kind]
    if kind not in _FOLDERS:
        return found
    newest = {e["id"]: e for e in found}     # a unit that was entered again counts once, at its newest entry, as in the module
    # a match set made only to compare two runs (``to_compare``) never stands for its run: the module finds it by itself when it compares
    return [e for e in found if newest[e["id"]] is e and not (kind == "match" and e.get("to_compare"))]


_FOLDERS = {"run": "runs", "match": "matches", "dataset": "datasets"}


def _manifest_of(root: Path, e: dict[str, Any], kind: str) -> dict[str, Any]:
    folder = _FOLDERS[kind]
    return _read_json(inside(LK.facts_root(root) if kind == "dataset" else root, safe_rel(e.get("manifest") or f"{folder}/{e['id']}/manifest.json")))


def manifest(root: Path, kind: str, ident: str) -> dict[str, Any]:
    """The manifest of a run (kind ``run``) or match set (``match``) that the catalog lists."""
    e = next((x for x in _entries(root, kind) if x["id"] == ident), None)
    if e is None:
        raise NotFound(f"this store has no {'match set' if kind == 'match' else 'run'} {ident[:80]!r}; it may be another store now, load the list again")
    return _manifest_of(root, e, kind)


# What is read from a manifest for the list, kept per id: ids are content addressed, so a manifest never changes under its id. Only
# what was read well is kept (a manifest that is being written is read again next time). Bounded, oldest dropped first.
_CACHE_MAX = 8192
_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
_cache_lock = threading.RLock()
_reg = MappingCache("sensor_state.manifests", _cache, max_items=_CACHE_MAX, sizer=lambda _v: 2000, lock=_cache_lock)   # small dicts of one kind: not measured one by one


def _summary(root: Path, e: dict[str, Any], kind: str, build: Callable[[dict[str, Any]], dict[str, Any]], what: str = "") -> dict[str, Any]:
    key = (root.resolve().as_posix(), f"{kind}{what}", e["id"])
    with _cache_lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    out = build(_manifest_of(root, e, kind))
    with _cache_lock:
        _cache[key] = out
    _reg.added(key)
    return out


def brief(root: Path, e: dict[str, Any], kind: str) -> dict[str, Any]:
    """The manifest of a catalog entry (with ``id``) without its file lists, which are nearly all of its size; read once per id. Do not change it."""
    return _summary(root, e, kind, lambda m: {**{k: v for k, v in m.items() if k != "files"}, "id": e["id"]}, "brief")


class Part(NamedTuple):
    """One data file of a manifest table for one recording ("" = several)."""
    file: str
    rows: int
    bytes: int
    linked: int                 # rows with a ``frame_key`` (all rows where the manifest does not tell): the evaluated frames of ``run_frame``


Parts = dict[str, dict[str, list[Part]]]       # table -> recording key -> files
_PARTS_MAX = 64                                # about 1 MB each for 1000 recordings
_parts: OrderedDict[tuple[str, str, str], Parts] = OrderedDict()
_parts_reg = MappingCache("sensor_state.manifest_files", _parts, max_items=_PARTS_MAX, lock=_cache_lock)


def parts(root: Path, e: dict[str, Any], kind: str) -> Parts:
    """The data files a manifest names, from the manifest alone (no data file is opened or looked at)."""
    key = (root.resolve().as_posix(), kind, e["id"])
    with _cache_lock:
        hit = _parts.get(key)
        if hit is not None:
            _parts.move_to_end(key)
            return hit
    files = _manifest_of(root, e, kind).get("files")
    out: Parts = {}
    for table, entry in (files.items() if isinstance(files, dict) else ()):
        if not isinstance(entry, dict):
            continue
        recs = entry["recordings"] if isinstance(entry.get("recordings"), dict) else {}
        rows_of: dict[str, list[Part]] = out.setdefault(str(table), {})
        for rk, rel, rows in _file_entries(entry):
            found = recs.get(rk)
            rec: dict[str, Any] = found if isinstance(found, dict) else {}
            unknown = rec.get("unknown_share")
            share = unknown.get("frame_key") if isinstance(unknown, dict) else None
            linked = round(rows * (1.0 - share)) if isinstance(share, int | float) else rows
            rows_of.setdefault(rk, []).append(Part(str(rel), rows, rec["bytes"] if isinstance(rec.get("bytes"), int) else 0, linked))
    with _cache_lock:
        _parts[key] = out
    _parts_reg.added(key)
    return out


def _run_summary(m: dict[str, Any]) -> dict[str, Any]:
    from_ = m.get("appended_from")
    return {"lowest_score": lowest_score(m), "appended_from": [str(x) for x in from_] if isinstance(from_, list) else []}


def _match_summary(m: dict[str, Any]) -> dict[str, Any]:
    strict = m["rules"].get("strict") or m["rules"][sorted(m["rules"])[0]]
    return {"distances": distances(m), "any_class": any(not r.get("same_class") for r in m["rules"].values()), "score_limit": strict.get("score_min")}


def lowest_score(run: dict[str, Any]) -> float | None:
    v = (run.get("limits") or {}).get("score_min")
    return float(v) if isinstance(v, int | float) else None


def distances(match: dict[str, Any]) -> list[float]:
    rules = match.get("rules") if isinstance(match.get("rules"), dict) else {}
    return sorted({float(r["distance_m"]) for r in rules.values() if isinstance(r, dict) and r.get("same_class") and isinstance(r.get("distance_m"), int | float)})


def overview(root: Path) -> dict[str, Any]:
    """``match_sets`` (newest first) with the run each belongs to, and ``unmatched`` runs: those with no match set that no newer run
    continues (a run that names them in ``appended_from``, directly or through a chain, is the one to match)."""
    catalog = _catalog(root)
    runs = {e["id"]: e for e in _entries(root, "run", catalog)}
    sets, matched = [], set()
    for e in reversed(_entries(root, "match", catalog)):
        rid = str(e.get("run_id") or "")
        run = runs.get(rid, {})
        row: dict[str, Any] = {"match_set_id": e["id"], "run_id": rid, "run_name": run.get("run_name") or rid[:12], "created_utc": e.get("created_utc"),
                               "dataset_version": e.get("dataset_version"), "recordings": e.get("recordings"), "source_kind": run.get("source_kind"),
                               "synthetic": run.get("source_kind") == "synthetic"}
        try:
            s = _summary(root, e, "match", _match_summary)
            low = _summary(root, runs[rid], "run", _run_summary)["lowest_score"] if rid in runs else lowest_score(manifest(root, "run", rid))
            row.update(distances=list(s["distances"]), any_class=s["any_class"], score_limit=s["score_limit"], lowest_score=low)
        except (BadRequest, NotFound, KeyError, IndexError, AttributeError, TypeError) as err:
            row["problem"] = f"its description cannot be read ({err})"
        matched.add(rid)
        sets.append(row)
    continued = _continued(root, runs)
    return {"match_sets": sets, "distances": list(DISTANCES),
            "unmatched": [{"run_id": r["id"], "run_name": r.get("run_name") or r["id"][:12], "source_kind": r.get("source_kind")}
                          for r in runs.values() if r["id"] not in matched and r["id"] not in continued]}


def _continued(root: Path, runs: dict[str, dict[str, Any]]) -> set[str]:
    """Ids of the runs that another run continues: all the runs named in ``appended_from``, and their predecessors in turn."""
    named: dict[str, list[str]] = {}
    for rid, e in runs.items():
        try:
            named[rid] = _summary(root, e, "run", _run_summary)["appended_from"]
        except (BadRequest, NotFound):
            named[rid] = []                  # a manifest that cannot be read yet names nobody: the run is listed as before
    out: set[str] = set()
    todo = [x for xs in named.values() for x in xs]
    while todo:
        x = todo.pop()
        if x not in out:
            out.add(x)
            todo += named.get(x, [])
    return out


def box(root: Path, run_id: str, recording_key: str, prediction_key: str) -> dict[str, Any]:
    """One stored box of a run, for the player: place, size, heading (degrees), class and score, in the axes of its frame."""
    import duckdb
    files = manifest(root, "run", run_id).get("files") or {}
    pred = files.get("prediction") if isinstance(files, dict) else None
    paths = [inside(root, rel) for rk, rel, _ in _file_entries(pred or {}) if rk in ("", recording_key)]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise NotFound("this run has no boxes for that recording")
    con = duckdb.connect(":memory:", config={"threads": 1, "autoinstall_known_extensions": False, "autoload_known_extensions": False})
    try:
        con.execute("SET allowed_directories = ?", [[root.resolve().as_posix()]])
        con.execute("SET enable_external_access = false")
        cols = ", ".join(f'"{c}" AS "{n}"' for n, c in BOX.items())
        row = con.execute(f"SELECT {cols} FROM read_parquet(?) WHERE prediction_key = ? LIMIT 1", [[p.as_posix() for p in paths], prediction_key]).fetchone()
    except duckdb.Error as e:
        raise BadRequest(f"the boxes of this run cannot be read: {str(e).splitlines()[0][:200]}") from e
    finally:
        con.close()
    if row is None:
        raise NotFound("this run has no such box")
    return dict(zip(BOX, row, strict=True))


def rules_with(match: dict[str, Any], want: tuple[float, ...] = DISTANCES) -> str:
    """The rules of a match set as a rule file (TOML) with the missing distances added. Its own rules and score limits stay as they
    are; an added rule has the score limits of the rule ``strict``."""
    rules = {k: dict(v) for k, v in (match.get("rules") or {}).items() if isinstance(v, dict) and ID_RE.match(str(k))}
    if not rules:
        raise BadRequest("this match set does not say with which rules it was made")
    like = rules.get("strict") or rules[sorted(rules)[0]]
    have = distances(match)
    for d in want:
        if not any(abs(d - x) < 1e-9 for x in have):
            name = {0.5: "near05m", 1.0: "near1m", 2.0: "strict", 4.0: "far4m"}.get(d, f"d{d:g}".replace(".", "_"))
            rules[name if name not in rules else f"{name}_added"] = {**like, "distance_m": d, "same_class": True}
    out = []
    for name, r in sorted(rules.items()):
        out += [f"[rule.{json.dumps(name)}]", f"distance_m = {float(r['distance_m'])!r}", f"same_class = {'true' if r.get('same_class') else 'false'}",
                f"score_min = {json.dumps('run') if r.get('score_min') is None else repr(float(r['score_min']))}"]
        if r.get("strategy"):
            out.append(f"strategy = {json.dumps(str(r['strategy']))}")
        if r.get("by_class"):
            out += [f"[rule.{json.dumps(name)}.score_min_by_class]", *(f"{json.dumps(str(c))} = {float(v)!r}" for c, v in sorted(r["by_class"].items()))]
        out.append("")
    return "\n".join(out)

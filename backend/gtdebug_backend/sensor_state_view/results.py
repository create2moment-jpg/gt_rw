"""Runs and match sets of a store (which model results there are, how they were matched) and one predicted box. Read only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound
from .catalog import ID_RE, _file_entries, _read_json
from .safepath import inside, safe_rel

DISTANCES = (0.5, 1.0, 2.0, 4.0)       # the match distances the metrics look at
BOX = {"prediction_key": "prediction_key", "class": "pred_class", "score": "score", "x_m": "pred_x_m", "y_m": "pred_y_m", "z_m": "pred_z_m",
       "length_m": "pred_length_m", "width_m": "pred_width_m", "height_m": "pred_height_m", "yaw_deg": "pred_yaw_deg"}


def _entries(root: Path, kind: str) -> list[dict[str, Any]]:
    """Catalog entries of one kind, oldest first (the order of the module: the file names begin with the time)."""
    out = []
    for p in sorted((root / "catalog").glob("*.json")):
        try:
            e = _read_json(p)
        except (BadRequest, NotFound):
            continue
        if e.get("kind") == kind and isinstance(e.get("id"), str) and ID_RE.match(e["id"]):
            out.append(e)
    return out


def manifest(root: Path, kind: str, ident: str) -> dict[str, Any]:
    """The manifest of a run (kind ``run``) or match set (``match``) that the catalog lists."""
    e = next((x for x in _entries(root, kind) if x["id"] == ident), None)
    if e is None:
        raise NotFound(f"this store has no {'match set' if kind == 'match' else 'run'} {ident[:80]!r}; it may be another store now, load the list again")
    folder = "matches" if kind == "match" else "runs"
    return _read_json(inside(root, safe_rel(e.get("manifest") or f"{folder}/{ident}/manifest.json")))


def lowest_score(run: dict[str, Any]) -> float | None:
    v = (run.get("limits") or {}).get("score_min")
    return float(v) if isinstance(v, int | float) else None


def distances(match: dict[str, Any]) -> list[float]:
    rules = match.get("rules") if isinstance(match.get("rules"), dict) else {}
    return sorted({float(r["distance_m"]) for r in rules.values() if isinstance(r, dict) and r.get("same_class") and isinstance(r.get("distance_m"), int | float)})


def overview(root: Path) -> dict[str, Any]:
    """``match_sets`` (newest first) with the run each belongs to, and ``unmatched`` runs."""
    runs = {e["id"]: e for e in _entries(root, "run")}
    sets, matched = [], set()
    for e in reversed(_entries(root, "match")):
        rid = str(e.get("run_id") or "")
        run = runs.get(rid, {})
        row: dict[str, Any] = {"match_set_id": e["id"], "run_id": rid, "run_name": run.get("run_name") or rid[:12], "created_utc": e.get("created_utc"),
                               "dataset_version": e.get("dataset_version"), "recordings": e.get("recordings"), "source_kind": run.get("source_kind"),
                               "synthetic": run.get("source_kind") == "synthetic"}
        try:
            m = manifest(root, "match", e["id"])
            strict = m["rules"].get("strict") or m["rules"][sorted(m["rules"])[0]]
            row.update(distances=distances(m), any_class=any(not r.get("same_class") for r in m["rules"].values()), score_limit=strict.get("score_min"),
                       lowest_score=lowest_score(manifest(root, "run", rid)))
        except (BadRequest, NotFound, KeyError, IndexError, AttributeError, TypeError) as err:
            row["problem"] = f"its description cannot be read ({err})"
        matched.add(rid)
        sets.append(row)
    return {"match_sets": sets, "distances": list(DISTANCES),
            "unmatched": [{"run_id": r["id"], "run_name": r.get("run_name") or r["id"][:12], "source_kind": r.get("source_kind")}
                          for r in runs.values() if r["id"] not in matched]}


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

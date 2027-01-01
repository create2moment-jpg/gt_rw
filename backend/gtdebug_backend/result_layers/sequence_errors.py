"""How many errors one model makes in every sequence, for the sequence finder of the workbench. Read only; counted as the table "This sequence" of the
Sensor Player counts (``frontend/js/tabs/ext/result_layers_logic.js``): same pairs, same frames, same labels, same rule for a wrong class.

    errors(view, family, distance, score) -> {"state": "ready" | "reading" | "failed" | "none",       none: this model is not matched with this distance
                                              "fields": [{"id": "errors.missed", "label", "group": "Errors", "kind": "number", "unit"?, "worse": "high" | "low"}],
                                              "recordings": {recording key: {field id: number}}}      only sequences with labels that the model evaluated

``family`` is the ``family`` of a layer, ``score`` the limit of its slider (None: the limit of the strict rule, per class where it has them)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound
from ..sensor_state_view import results as R
from ..sensor_state_view.linked import facts_root
from ..sensor_state_view.safepath import inside
from ..sensor_state_view.service import View
from .catalogue import facts_of
from .sequence_words import Words
from .store_provider import family_of, release_limits

CHUNK = 24                      # recordings read together: the boxes of all of them do not fit a small machine
NONE: dict[str, Any] = {"state": "none", "fields": [], "recordings": {}}
FIELDS: tuple[dict[str, Any], ...] = (
    {"id": "errors.missed", "label": "missed", "group": "Errors", "kind": "number", "worse": "high"},
    {"id": "errors.class", "label": "wrong class", "group": "Errors", "kind": "number", "worse": "high"},
    {"id": "errors.false", "label": "false boxes", "group": "Errors", "kind": "number", "worse": "high"},
    {"id": "errors.recall", "label": "recall", "group": "Errors", "kind": "number", "unit": "%", "worse": "low"},
    {"id": "errors.precision", "label": "precision", "group": "Errors", "kind": "number", "unit": "%", "worse": "low"},
)
_SQL = (
    """CREATE OR REPLACE TEMP TABLE ev AS SELECT recording_key AS rk, frame_key AS fk, prediction_time_ns AS t, bool_or(link_status = 'not_labelled') AS bare
       FROM read_parquet($frames, union_by_name = true) WHERE frame_key IS NOT NULL AND link_status <> 'no_frame' AND recording_key IN (SELECT rk FROM ask) GROUP BY ALL""",
    """CREATE OR REPLACE TEMP TABLE lab AS SELECT o.recording_key AS rk, o.object_key AS ok, o.frame_key AS fk, o.class AS cls, o.x_m AS x, o.y_m AS y, {counted} AS counted
       FROM read_parquet($objects, union_by_name = true) o WHERE o.frame_key IN (SELECT fk FROM ev)""",
    """CREATE OR REPLACE TEMP TABLE m AS SELECT m.recording_key AS rk, m.object_key AS ok, m.prediction_key AS pk, m.result
       FROM read_parquet($matches, union_by_name = true) m JOIN ask ON ask.rk = m.recording_key AND ask.rule = m.rule_id""",
    """CREATE OR REPLACE TEMP TABLE box AS SELECT ev.rk, ev.fk, p.prediction_key AS pk, p.pred_class AS cls, p.pred_x_m AS x, p.pred_y_m AS y, lab.ok, p.score,
              p.score >= coalesce(need.v, ask.base) AS shown,
              coalesce(m.result, '') NOT IN ('not_supported', 'ignored', 'outside_range') AND NOT ev.bare AS fits
       FROM read_parquet($boxes, union_by_name = true) p JOIN ev ON ev.rk = p.recording_key AND ev.t = p.prediction_time_ns JOIN ask ON ask.rk = ev.rk
       LEFT JOIN need ON need.rk = ev.rk AND need.cls = p.pred_class
       LEFT JOIN m ON m.pk = p.prediction_key AND m.rk = ev.rk LEFT JOIN lab ON lab.ok = m.ok
       WHERE p.score IS NOT NULL AND p.pred_x_m IS NOT NULL AND p.pred_y_m IS NOT NULL""",
    """CREATE OR REPLACE TEMP TABLE judged AS SELECT l.*, coalesce(b.hit, false) AS hit FROM lab l LEFT JOIN (SELECT ok, arg_max(shown, score) AS hit FROM box WHERE ok IS NOT NULL GROUP BY 1) b USING (ok)
       WHERE l.counted AND l.ok NOT IN (SELECT ok FROM m WHERE ok IS NOT NULL AND result IN ('not_supported', 'ignored', 'outside_range'))""",
    "CREATE OR REPLACE TEMP TABLE wrong AS SELECT rk, fk, pk, cls, x, y FROM box WHERE ok IS NULL AND fits AND shown",
)
_NEAR = """SELECT l.rk, l.ok, w.pk FROM judged l JOIN wrong w ON w.fk = l.fk AND w.cls <> l.cls
           WHERE NOT l.hit AND sqrt((w.x - l.x) ** 2 + (w.y - l.y) ** 2) <= $distance ORDER BY sqrt((w.x - l.x) ** 2 + (w.y - l.y) ** 2), l.ok, w.pk"""


def read(root: Path, files: R.Parts, ask: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Recording key -> field id -> number. ``files``: the tables prediction, run_frame, match and object per recording; ``ask``: recording key ->
    ``{"rule", "base", "by_class", "distance", "counted"}``."""
    import duckdb
    facts = facts_root(root)
    con = duckdb.connect(":memory:", config={"threads": 4, "memory_limit": "2GB", "autoinstall_known_extensions": False, "autoload_known_extensions": False})
    out: dict[str, dict[str, Any]] = {}
    try:
        con.execute("SET allowed_directories = ?", [sorted({root.resolve().as_posix(), facts.resolve().as_posix()})])
        con.execute("SET enable_external_access = false")
        con.execute("CREATE TEMP TABLE ask (rk VARCHAR, rule VARCHAR, base DOUBLE)")
        con.execute("CREATE TEMP TABLE need (rk VARCHAR, cls VARCHAR, v DOUBLE)")
        keys = sorted(ask)
        for at in range(0, len(keys), CHUNK):
            some = keys[at:at + CHUNK]

            def paths(table: str, base: Path = root, some: list[str] = some) -> list[str]:
                have = files.get(table, {})
                found = {inside(base, p.file) for k in ("", *some) for p in have.get(k, [])}
                return sorted(p.as_posix() for p in found if p.is_file())

            named = {"$frames": paths("run_frame"), "$objects": paths("object", facts), "$matches": paths("match"), "$boxes": paths("prediction")}
            if not all(named.values()):
                continue
            con.execute("DELETE FROM ask")
            con.execute("DELETE FROM need")
            con.executemany("INSERT INTO ask VALUES (?, ?, ?)", [[k, ask[k]["rule"], ask[k]["base"]] for k in some])
            limits = [[k, c, v] for k in some for c, v in ask[k]["by_class"].items()]
            if limits:
                con.executemany("INSERT INTO need VALUES (?, ?, ?)", limits)
            for sql in _SQL:
                con.execute(sql.format(counted=ask[some[0]]["counted"]), {n[1:]: v for n, v in named.items() if n in sql})
            seen: dict[str, int] = {}
            used: set[tuple[str, str]] = set()
            for rk, label, box in con.execute(_NEAR, {"distance": ask[some[0]]["distance"]}).fetchall():
                if ("label", label) not in used and ("box", box) not in used:                 # nearest first, each label and box once
                    used |= {("label", label), ("box", box)}
                    seen[rk] = seen.get(rk, 0) + 1
            free = dict(con.execute("SELECT rk, count(*) FROM wrong GROUP BY 1").fetchall())
            for rk, hits, n in con.execute("SELECT rk, count(*) FILTER (hit), count(*) FROM judged GROUP BY 1").fetchall():
                wrong, boxes = seen.get(rk, 0), int(free.get(rk, 0))
                doc = out[str(rk)] = {"errors.missed": n - hits - wrong, "errors.class": wrong, "errors.false": boxes - wrong, "errors.recall": round(100 * hits / n)}
                if hits + boxes:
                    doc["errors.precision"] = round(100 * hits / (hits + boxes))
        return out
    finally:
        con.close()


_errors = Words(read=read, name="sequence-errors")


def plan(root: Path, family: str, distance: float, score: float | None) -> tuple[str, R.Parts, dict[str, dict[str, Any]]]:
    """(what the numbers depend on, the files, what is asked per recording). Of the family the newest run that covers a recording counts, and of that run the
    newest match set, as in the player."""
    version, facts, columns = facts_of(root)
    if version is None:
        return "", {}, {}
    catalog = R._catalog(root)
    runs = {e["id"]: e for e in R._entries(root, "run", catalog)}
    age = {rid: n for n, rid in enumerate(runs)}
    counted = "coalesce(o.kind, 'object') = 'object'" if "kind" in columns.get("object", {}) else "true"
    files: R.Parts = {"object": facts.get("object", {}), "prediction": {}, "run_frame": {}, "match": {}}
    ask: dict[str, dict[str, Any]] = {}
    newest: dict[str, tuple[int, str]] = {}
    for e in R._entries(root, "match", catalog):
        if e.get("dataset_version") != version:
            continue
        try:
            match = R.brief(root, e, "match")
            run_id = str(match.get("run_id") or "")
            if run_id not in runs or family_of(run := R.brief(root, runs[run_id], "run")) != family:
                continue
            rule = next((rid for rid, r in sorted((match.get("rules") or {}).items())
                         if isinstance(r, dict) and r.get("same_class") and abs(float(r.get("distance_m") or 0) - distance) < 1e-9), None)
            if rule is None:
                continue
            matched, boxes = R.parts(root, e, "match"), R.parts(root, runs[run_id], "run")
            floor, base, by_class = release_limits(run, match)
        except (BadRequest, NotFound):
            continue                                    # one damaged run hides only itself
        if score is not None:
            base, by_class = max(floor, score), {}
        have = boxes.get("prediction", {})
        for rk in matched.get("run_frame", {}):
            if not rk or not (have.get(rk) or have.get("")) or age[run_id] < newest.get(rk, (-1, ""))[0]:
                continue
            newest[rk] = (age[run_id], e["id"])
            ask[rk] = {"rule": rule, "base": base, "by_class": by_class, "distance": distance, "counted": counted}
            for table, source in (("prediction", have), ("run_frame", matched["run_frame"]), ("match", matched.get("match", {}))):
                files[table][rk] = [*source.get("", []), *source.get(rk, [])]
    return "|".join([version, family, f"{distance:g}", "" if score is None else f"{score:.4f}", *sorted({i for _, i in newest.values()})]), files, ask


def errors(view: View, family: str, distance: float, score: float | None) -> dict[str, Any]:
    if not family or len(family) > 200:
        raise BadRequest("family: the family of one model result")
    if not (math.isfinite(distance) and 0.05 <= distance <= 100):
        raise BadRequest("distance is a number from 0.05 to 100 (metres)")
    if score is not None and not (math.isfinite(score) and 0 <= score <= 1):
        raise BadRequest("score is a number from 0 to 1")
    root = view.store_root()
    key, files, ask = plan(root, family, distance, score)
    if not ask:
        return NONE
    got, state = _errors.get(root, key, files, ask)
    used = {k for doc in got.values() for k in doc}
    return {"state": state, "fields": [f for f in FIELDS if f["id"] in used], "recordings": got}

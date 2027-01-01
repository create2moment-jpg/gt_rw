"""``export`` (module export_tables): the tables of a store as Parquet files and one CSV of metrics, for other tools (DuckDB, a notebook, Spark).

Files in the output folder (written under a temporary name and renamed, so a stopped export never leaves a half file and a second run
replaces the first):

* ``objects.parquet``  every label (view ``label_v``: facts, scene facts, frame and recording columns) with the result of the match set
  at one rule (``match_*`` columns). Without a run the ``match_*`` and ``run_*`` columns are absent.
* ``boxes.parquet``    every stored box with its path facts and its result (only with a run).
* ``frames.parquet``   the frames, with ``evaluated`` / ``link_offset_ms`` / ``run_n_predictions`` when there is a run.
* ``recordings.parquet`` the recordings with their scene facts.
* ``metrics.csv``      every condition query (shipped filters and the ``*.sql`` files of ``--filters``), overall and by class and by
  distance band; one query that fails gives a row with ``error`` and the export goes on.
* ``README.txt``       the columns and five DuckDB lines.

The numbers of ``metrics.csv`` are those of :func:`sensor_state.metrics.engine.compute`; the result columns of ``objects`` / ``boxes`` are
the ``result`` of the ``match`` table (what ``match`` decided at the score limit of the rule), nothing is derived again here.
"""

from __future__ import annotations

import contextlib
import csv
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from sensor_state.core.errors import Problem, UsageError
from sensor_state.core.redact import safe_error
from sensor_state.metrics import engine
from sensor_state.metrics import selection as sel
from sensor_state.metrics.rows import Run, has_match_set, make_run, open_facts, open_run
from sensor_state.questions import ask, eval_range
from sensor_state.sets import SensorFacts, describe
from sensor_state.sets.label import label_lines, label_of
from sensor_state.store import Location, open_existing, refuse_below_base

DEFAULT_DIR = "export"
METRIC_COLUMNS = ("query", "title", "by", "group", "label_kind", "distance_m", "labels", "tp", "fn", "fp", "recall", "precision", "f1",
                  "ap_map", "unknown_labels", "unknown_false_boxes", "run_name", "error", "sensor_set")
BOX_COLUMNS = ("prediction_key", "recording_key", "frame_key", "prediction_time_ns", "pred_index", "score", "class", "source_class", "x_m",
               "y_m", "z_m", "length_m", "width_m", "height_m", "yaw_deg", "distance_m", "bearing_deg", "vx_m_s", "vy_m_s", "speed_m_s",
               "pred_track_id", "path_status", "path_offset_m", "path_distance_m", "path_beyond_m", "road_place", "lane_rel", "in_ego_path",
               "heading_to_path_deg")
_MATCH_COLUMNS = {
    "sensor_set": "the sensor set the camera, radar and lidar values of this row follow ('as built': every sensor the build counted)",
    "match_rule": "rule used for the match columns (strict at --distance)",
    "match_result": "what the match decided: hit, miss, below_score, false, not_supported, ignored, outside_range (farther away than the model is judged); empty = the frame was not evaluated",
    "match_hit": "true when match_result is hit; empty for what counts nowhere (ignored, outside_range, not_supported), so avg(match_hit) over labels is the recall",
    "match_prediction_key": "the box paired with this label (empty for a miss)",
    "match_object_key": "the label paired with this box (empty for a false box)",
    "match_score": "score of the paired box",
    "match_distance_m": "distance between the centres of the pair, m",
    "match_x_error_m": "box minus label, forward, m",
    "match_y_error_m": "box minus label, left, m",
    "match_yaw_error_deg": "box minus label heading, deg (-180..180)",
}


_NO_CLASS = "not given with --any-class: the condition uses the class, and a box of another class would count as found"


def _lit(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _band_case(column: str = "distance_m") -> str:
    edges = [e for e in ask.DEFAULT_BANDS if e != float("inf")]
    parts = [f"WHEN {column} < {edges[i + 1]:g} THEN '{edges[i]:g}-{edges[i + 1]:g}'" for i in range(len(edges) - 1)]
    return f"CASE WHEN {column} IS NULL THEN 'unknown' {' '.join(parts)} ELSE '{edges[-1]:g}-inf' END"


def _copy(con: duckdb.DuckDBPyConnection, select: str, target: Path) -> int:
    row = con.execute(f"COPY ({select}) TO {_lit(target.as_posix())} (FORMAT parquet, COMPRESSION zstd)").fetchone()
    return int(row[0]) if row else 0


def _num(v: Any) -> Any:
    return "" if v is None else v


def _metric_rows(q: sel.Selection, res: Mapping[str, Any], distance: float, run_name: str) -> list[dict[str, Any]]:
    """Per label kind the overall row and its classes, then per label kind the distance bands. With any class there are no classes, and the bands of a
    label kind follow its overall row."""
    out, bands = [], []
    base = {"query": q.name, "title": q.title, "distance_m": distance, "run_name": run_name, "error": ""}

    def groups(a: Mapping[str, Any], by: str, field: str) -> list[dict[str, Any]]:
        return [{**base, "label_kind": a.get("label_kind") or "", "by": by, **{k: g[k] for k in ("group", "labels", "tp", "fn", "fp", "recall", "precision", "f1")}}
                for g in a.get(field, [])]

    for a in res["answers"]:
        c = a["counts"]
        ap = a.get("ap", {})
        out.append({**base, "label_kind": a.get("label_kind") or "", "by": "all", "group": "", "labels": c["labels"], "tp": c["tp"], "fn": c["fn"], "fp": c["fp"],
                    "recall": a["recall"]["value"], "precision": a["precision"]["value"], "f1": a["f1"]["value"],
                    "ap_map": ap.get("map") if ap.get("available") else None, "unknown_labels": a["unknown"]["labels"],
                    "unknown_false_boxes": a["unknown"]["false_boxes"]})
        out += groups(a, "class", "by")
        (bands if "by" in a else out).extend(groups(a, "distance", "by_distance"))
    return out + bands


def _facts_rows(con: duckdb.DuckDBPyConnection, q: sel.Selection, by: str) -> list[dict[str, Any]]:
    sel.check_condition(con, q.text)
    cond = sel.combine([q])
    grp = {"all": "''", "class": "coalesce(class, 'unknown')", "distance": _band_case()}[by]
    rows = con.execute(f"SELECT {grp} AS g, count(*) FILTER (WHERE {cond} IS TRUE), count(*) FILTER (WHERE {cond} IS NULL) "
                       "FROM label_v WHERE kind = 'object' GROUP BY g ORDER BY g").fetchall()
    return [{"query": q.name, "title": q.title, "by": by, "group": g, "labels": n, "unknown_labels": u, "error": ""}
            for g, n, u in rows if n or u]


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(METRIC_COLUMNS)
        for r in rows:
            w.writerow([_num(r.get(c)) for c in METRIC_COLUMNS])


def _metrics(store: str | Location, con: duckdb.DuckDBPyConnection, match_set: str | None, dirs: Sequence[str], distance: float, run_name: str,
             timeout_s: float, problems: list[Problem], sensor: SensorFacts, sensor_set: str | None, any_class: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # one locked connection for all queries: the sensor set is computed once
    shared = open_run(store, match_set, sensor_set=sensor_set) if match_set is not None else None
    for q in (s for s in sel.list_files(dirs) if s.kind == sel.CONDITION):
        got: list[dict[str, Any]] = []
        try:
            if shared is None:
                sensor.ensure(q.text)
                for by in ("all", "class", "distance"):
                    got += _facts_rows(con, q, by)
            elif any_class and sel.mentions(q.text, ("class",)):
                got = [{"query": q.name, "title": q.title, "by": "all", "error": _NO_CLASS, "run_name": run_name}]
            else:
                # asked once per query: ``detail`` gives the distance bands from the rows that were read for the classes
                res = engine.compute(store, names=[q.name], filters_dirs=dirs, opened=[shared], distance=distance, by=None if any_class else "class",
                                     any_class=any_class, timeout_s=timeout_s, sensor_set=sensor_set, detail=True, group_intervals=False)
                got = _metric_rows(q, res, distance, run_name)
        except Exception as exc:  # one query never stops the export
            problems.append(Problem("QUERY_FAILED", q.name, safe_error(exc)))
            got = [{"query": q.name, "title": q.title, "by": "all", "error": safe_error(exc), "run_name": run_name}]
        rows += got
    return [{**r, "sensor_set": sensor.current.name} for r in rows]


def _readme(columns: Mapping[str, Mapping[str, str]], has_run: bool, run_name: str, rule: str, distance: float, said: Sequence[str] = (), any_class: bool = False) -> str:
    out = ["sensor_state export", "",
           "Parquet files and one CSV; read them with DuckDB, pandas, Spark. Unknown values are empty (NULL), never 0 or no.", ""]
    if has_run:
        out += [f"Run: {run_name or '(unnamed)'}; match columns use the rule '{rule}' ({'any class, ' if any_class else ''}match distance {distance:g} m).",
                *(["With any class a box of another class counts as found: metrics.csv has no rows by class and no AP."] if any_class else []), *said, ""]
    else:
        out += ["This store has no run: there are no boxes.parquet and no match_* columns; metrics.csv holds counts of objects only.", ""]
    for table, cols in columns.items():
        out.append(f"{table}")
        out += [f"  {n:<28} {t:<10} {m}" for n, (t, m) in ((n, (v.split("|", 1)[0], v.split("|", 1)[1])) for n, v in cols.items())]
        out.append("")
    out += ["metrics.csv", "  query / title   the condition query (shipped filters and the *.sql files of the queries folder)",
            "  by / group      all, class, distance (bands 0-20, 20-40, 40-60, 60-80, 80-inf m)",
            "  labels tp fn fp counts of the selection (fp only where boxes have the facts); recall precision f1 ratios, empty = not defined",
            "  ap_map          mean AP over the classes (empty = not available)", "  unknown_*       objects or boxes whose membership is unknown (the range 'if unknown counted')",
            "  error           the query failed; the text says why", "  sensor_set      the sensor set the facts follow", "",
            "Examples (DuckDB):",
            "  SELECT class, count(*) FROM 'objects.parquet' WHERE kind = 'object' GROUP BY 1 ORDER BY 2 DESC;",
            "  SELECT road_type, time_of_day, count(*) FROM 'recordings.parquet' GROUP BY ALL;",
            "  SELECT camera_visibility, count(*), avg(radar_points) FROM 'objects.parquet' WHERE kind = 'object' GROUP BY 1;",
            "  SELECT class, match_result, count(*) FROM 'objects.parquet' WHERE kind = 'object' GROUP BY ALL ORDER BY 1, 2;",
            "  SELECT * FROM 'metrics.csv' WHERE by = 'all' ORDER BY f1 NULLS LAST;", ""]
    return "\n".join(out)


def _describe(con: duckdb.DuckDBPyConnection, path: Path, meaning: Mapping[str, str]) -> dict[str, str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet({_lit(path.as_posix())})").fetchall()
    return {r[0]: f"{r[1]}|{meaning.get(r[0], '')}" for r in rows}


def export(store: str | Location, *, out: str | None = None, run: str | None = None, distance: float = 2.0, filters_dirs: Sequence[str] = (),
           version: str | None = None, timeout_s: float = 600.0, with_metrics: bool = True, meanings: Mapping[str, str] | None = None,
           sensor_set: str | None = None, any_class: bool = False) -> tuple[dict[str, Any], list[Problem]]:
    """Write the export of ``store``. ``run``: run name or id (default: the newest match set; none: facts only).
    ``meanings``: column name -> text for README.txt (the app passes the ``schema`` command text). ``sensor_set``: which sensor set the
    camera, radar and lidar values follow (a name, ``own`` = the run's, ``as-built``). ``any_class``: match columns and metrics.csv follow the rule in which a box of any class finds a label."""
    loc = open_existing(store)
    if not loc.is_local:
        raise UsageError("export reads stores in a local folder only (version 1)")
    match_set = engine.resolve_match_set(store, run) if run else None
    if match_set is None and has_match_set(store) and version is None:
        match_set = ""  # the newest
    if any_class and match_set is None:
        raise UsageError("--any-class needs a run that is matched; this export has facts only. Run `match` first")
    target = Path(out) if out else Path(loc.root) / DEFAULT_DIR
    refuse_below_base(loc, str(target))
    target.mkdir(parents=True, exist_ok=True)
    work = target / f".writing_{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    problems: list[Problem] = []
    tables: dict[str, dict[str, Any]] = {}
    runobj: Run | None = None
    try:
        if match_set is not None:
            con, info, notes = ask.connect(store, match_set or None, sensor_set)
            sensor: SensorFacts = info["sensor"]
            runobj = make_run(con, index=0, store=store, match_set_id=info["match_set_id"], run_id=info["match"]["run_id"],
                              run_name=str(info["run"].get("run_name", "")), dataset_version=info["dataset_version"], match=info["match"],
                              run=info["run"], lock_folder=None, notes=notes, sensor=sensor, ranges=info["range"])
            rule = runobj.rule_for(distance, any_class)
            if rule is None and any_class:
                raise UsageError(f"this match set has no rule with {distance:g} m and any class. Match again (no GPU) with `match --run RUN --rules FILE`, where FILE also "
                                 f"has a rule with distance_m = {distance:g} and same_class = false; or choose another --distance")
            if rule is None:
                raise UsageError(f"this match set has no rule with {distance:g} m (it has {', '.join(f'{d:g}' for d in runobj.distances())}); "
                                 "choose one of them with --distance")
            match_set = info["match_set_id"]
            run_name = runobj.run_name
            m = (f"m.rule_id AS match_rule, m.result AS match_result, CASE WHEN m.result NOT IN {eval_range.NOT_COUNTED} THEN m.result = 'hit' END AS match_hit, m.score AS match_score, "
                 "m.match_distance_m AS match_distance_m, m.x_error_m AS match_x_error_m, m.y_error_m AS match_y_error_m, "
                 "m.yaw_error_deg AS match_yaw_error_deg")
            ident = f"{_lit(runobj.run_id)} AS run_id, {_lit(run_name)} AS run_name"
            on = f"m.rule_id = {_lit(rule)}"
            plan = {
                "objects": f"SELECT o.*, {ident}, {_lit(sensor.current.name)} AS sensor_set, {m}, m.prediction_key AS match_prediction_key FROM label_v o "
                           f"LEFT JOIN match m ON m.object_key = o.object_key AND {on}",
                "boxes": f"SELECT {', '.join('b.' + c for c in BOX_COLUMNS)}, {ident}, {m}, m.object_key AS match_object_key FROM box_v b "
                         f"LEFT JOIN match m ON m.prediction_key = b.prediction_key AND {on}",
                "frames": f"SELECT f.*, (rf.frame_key IS NOT NULL) AS evaluated, rf.link_offset_ms AS link_offset_ms, "
                          f"rf.n_predictions AS run_n_predictions, {ident} FROM frame f "
                          "LEFT JOIN run_frame rf ON rf.frame_key = f.frame_key AND rf.link_status = 'ok'",
                "recordings": "SELECT r.*, s.* EXCLUDE (recording_key) FROM recording r LEFT JOIN recording_scene s ON s.recording_key = r.recording_key",
            }
        else:
            facts = open_facts(store, version, lock_it=False, sensor_set=sensor_set)
            con, run_name, rule, sensor = facts.con, "", "", facts.sensor
            plan = {
                "objects": f"SELECT *, {_lit(sensor.current.name)} AS sensor_set FROM label_v",
                "frames": "SELECT * FROM frame",
                "recordings": "SELECT r.*, s.* EXCLUDE (recording_key) FROM recording r LEFT JOIN recording_scene s ON s.recording_key = r.recording_key",
            }
        sensor.ensure()  # every column is written
        meaning = dict(meanings or {})
        meaning.update(_MATCH_COLUMNS)
        if any_class:
            meaning["match_rule"] = "rule used for the match columns (any class at --distance)"
        columns: dict[str, dict[str, str]] = {}
        for name, select in plan.items():
            part = work / f"{name}.parquet"
            tables[name] = {"file": f"{name}.parquet", "rows": _copy(con, select, part)}
            columns[f"{name}.parquet"] = _describe(con, part, meaning)
        if with_metrics:
            rows = _metrics(store, con, match_set, filters_dirs, distance, run_name, timeout_s, problems, sensor, sensor_set, any_class)
            _write_csv(work / "metrics.csv", rows)
            tables["metrics"] = {"file": "metrics.csv", "rows": len(rows)}
        said = label_lines(label_of(open_existing(store), runobj.run_id)) if runobj else []
        if runobj:
            range_said = [text for _, text in eval_range.said([runobj.ranges], [rule])]
            runobj.notes.extend(range_said)
            said += [f"{text[:1].upper()}{text[1:]}." for text in range_said]
        (work / "README.txt").write_text(_readme(columns, runobj is not None, run_name, rule, distance, said, any_class), encoding="utf-8", newline="\n")
        for p in sorted(work.iterdir()):  # rename last: a stopped export leaves the old files whole
            os.replace(p, target / p.name)
        if runobj is None:
            for stale in ("boxes.parquet",):  # an older export with a run must not stay next to facts only
                with contextlib.suppress(OSError):
                    (target / stale).unlink()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    result = {"out": DEFAULT_DIR if out is None else ".", "default_folder": out is None, "run_name": run_name or None, "run_id": runobj.run_id if runobj else None,
              "match_set_id": match_set or None, "rule": rule or None, "distance_m": distance if runobj else None, "any_class": any_class,
              "evaluation_range": runobj.ranges.info(rule) if runobj else None,
              "tables": tables, "facts_only": runobj is None, "notes": list(runobj.notes) if runobj else [],
              "sensor_set": describe([sensor], sensor.current)}
    return result, problems


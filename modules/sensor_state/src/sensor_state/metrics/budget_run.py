"""``budget``: what one perfect repair would gain, for a run of a store (design SS-4; the repairs are in :mod:`sensor_state.metrics.budget`).

The question (selection, run, match distance, score limit, evaluation range, label kind) is the one of ``metrics``, and so are its messages. The counts
of today are made twice: by ``metrics`` itself, and from the pairs that the repairs work on. They must be equal for the whole run, every class and every
distance band, together with the number of sequences behind each interval; otherwise :class:`BudgetMismatch` and no table.

``compute`` returns a plain dictionary (schema ``budget``). It reads only: no table is written.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sensor_state.core.errors import BudgetMismatch, UsageError
from sensor_state.matching.port import MatchRule
from sensor_state.metrics import budget as bg
from sensor_state.metrics import engine
from sensor_state.metrics import numbers as nb
from sensor_state.metrics import selection as sel
from sensor_state.metrics import why_causes as wc
from sensor_state.metrics import why_config as cfg
from sensor_state.metrics.label_kind import kind_in_use
from sensor_state.metrics.rows import Run, open_run
from sensor_state.metrics.weakspots import _pairs
from sensor_state.questions.ask import DEFAULT_BANDS
from sensor_state.questions.eval_range import NOT_COUNTED
from sensor_state.store.duckdb_compat import arrow_table
from sensor_state.store.location import Location

SCHEMA_VERSION = "1"
# repair -> (the wish in a few words, what is wrong today)
TITLES: dict[str, tuple[str, str]] = {
    "place": ("boxes in the right place", "a box of the right class is near the missed object, up to 4 m, but too far off to count"),
    "class": ("boxes with the right class", "a box is on the missed object, with the name of another class"),
    "score": ("scores high enough", "a box is there, but its score is under the limit; simply lowering the limit also adds false boxes"),
    "duplicate": ("no double boxes", "a second box on an object that has its box already"),
    "nothing_near": ("no boxes on nothing", "a false box with no labelled object within 4 m"),
    "never_found": ("found at all or close enough", "a missed object with no unused box of its class within 4 m, none of another class on it, and none of its own under the limit"),
    "no_support": ("without objects the sensors do not see", "the camera does not see it and the radar has almost no points on it"),
    "ignore": ("without boxes in ignore regions", "the labels say that nothing is judged there"),
    bg.ALL: ("all of these together", ""),
    bg.REST: ("false boxes that are in no line above", ""),
    "rest_other_class": ("a box of another class on an object that is found", ""),
    "rest_outside": ("beside an object that is not judged (outside the range or grid, or not a class of the model)", ""),
    "rest_beside_found": ("near a found object, up to 4 m, but no double box", ""),
    "rest_beside_missed": ("near a missed object, up to 4 m, but of another class or not needed", ""),
    "rest_no_place": ("a box without a known place", ""),
}


def compute(store: str | Location, *, names: Sequence[str] = (), where: Sequence[str] = (), files: Sequence[str] = (), filters_dirs: Sequence[str] = (),
            runs: Sequence[str] = (), score: float | None = None, distance: float = 2.0, any_class: bool = False, label_kind: str | None = None,
            sensor_set: str | None = None, opened: Run | None = None) -> dict[str, Any]:
    """The error budget of one run. The arguments are those of ``metrics``; ``label_kind``: manual or auto (default: the kind with most labels);
    ``opened``: a run that is open already (tests). :class:`UsageError`: two runs, a score below the stored ones, no rule with this distance, a selection
    on facts that only labels have, a complete SELECT."""
    began = time.monotonic()
    if len(runs) > 1:
        raise UsageError("--run: the error budget is for one run")
    if any(p.kind == sel.SELECT for p in engine._parts(names, where, files, filters_dirs)):
        raise UsageError("a complete SELECT is a table, not a selection: use a condition")
    run = opened if opened is not None else open_run(store, engine.resolve_match_set(store, runs[0]) if runs else None, 0, sensor_set)
    try:
        return engine._plain(_compute(run, store, {"names": names, "where": where, "files": files, "filters_dirs": filters_dirs}, score, float(distance), any_class,
                                      label_kind, sensor_set, began))
    finally:
        if opened is None:
            run.con.close()


def _compute(run: Run, store: str | Location, question: Mapping[str, Any], score: float | None, distance: float, any_class: bool, label_kind: str | None,
             sensor_set: str | None, began: float) -> dict[str, Any]:
    told = engine.compute(store, **question, score=score, distance=distance, any_class=any_class, by=None if any_class else "class", opened=[run],
                          sensor_set=sensor_set, detail=True, with_ap=False)  # checks the question, chooses the objects and says what a reader must know
    if not run.box_defined:
        raise UsageError(f"the error budget needs false boxes: {sel.explain_label_only(run.bound)}. Use facts that boxes have too")
    messages: list[dict[str, str]] = [{"level": "note", "text": run.version_note}] if run.version_note else []
    messages += told["messages"]
    rule = run.rule_for(distance, any_class)
    assert rule is not None  # metrics refused the question otherwise
    _pairs(run, rule, score, run.lowest_stored)
    kinds = wc.label_kinds(run)
    kind, only = kind_in_use(kinds, label_kind or None)
    if len([k for k in kinds if k is not None]) < 2:
        only = None  # as metrics: labels of unknown kind are counted with the one known kind
    elif label_kind is None:
        messages.append({"level": "note", "text": f"the labels are of two kinds ({', '.join(str(k) for k in kinds)}) and are never mixed: this answer is about the {kind} labels. "
                                                  "Choose with --label-kind"})
    scene, notes = _scene(run, rule, only)
    messages += notes
    result = bg.budget(scene, MatchRule(distance, not any_class))
    answer = next((a for a in told["answers"] if a["label_kind"] == only), None)
    _check(result, answer)
    assert answer is not None
    said = bg.verdict(result)
    now = result.today[bg.ALL, bg.ALL]
    return {
        "schema_version": SCHEMA_VERSION, "kind": "budget", "store": str(store), "runs": told["runs"], "selection": told["selection"],
        "settings": {**told["operating_point"], "label_kind": kind, "limits": {k: cfg.LIMITS[k] for k in ("place_m", "duplicate_m", "radar_min_points")}},
        "today": {**{k: answer["counts"][k] for k in ("labels", "tp", "fn", "fp")}, "unknown_labels": now.hu + now.mu, "unknown_false": now.fu,
                  **{k: answer[k]["value"] for k in ("recall", "precision", "f1")}, "interval": answer["interval"]["interval"],
                  "sequences": answer["interval"]["recordings"], "sequences_needed": answer["interval"]["needed"]},
        "cells": [{"class": c, "band": b, "labels": n.labels, "tp": n.tp, "fn": n.fn, "fp": n.fp} for (c, b), n in result.today.items()],
        "rows": [_row(r) for r in result.rows], "verdict": _verdict(said), "ruler_first": list(result.ruler_first),
        "repairs": {k: {"title": t, "today": why, "kind": bg.KINDS.get(k)} for k, (t, why) in TITLES.items()},
        "sensor_set": told["sensor_set"], "messages": messages, "seconds": round(time.monotonic() - began, 2)}


def _verdict(v: bg.Verdict) -> dict[str, Any]:
    return {"state": v.state, "largest": list(v.largest), "overlap": None if v.overlap is None else {**dataclasses.asdict(v.overlap), "same": v.overlap.same},
            "rest_large": v.rest_large}


def _row(r: bg.BudgetRow) -> dict[str, Any]:
    d = dataclasses.asdict(r)
    return {"repair": d.pop("repair"), "kind": d.pop("kind"), "class": d.pop("cls"), **d}


# ------------------------------------------------------------------------------------------------------------------- the self-check
def _check(result: bg.Budget, answer: Mapping[str, Any] | None) -> None:
    """The counts the repairs start from against those of ``metrics``: whole run, classes and bands."""
    def counts(c: Mapping[str, Any]) -> dict[str, int]:
        return {k: c[k] for k in ("labels", "tp", "fn", "fp")}

    sequences = {(r.cls, r.band): r.sequences for r in result.rows}
    ours = {place: {**counts(c.as_dict()), "sequences": sequences[place]} for place, c in result.today.items()}
    want: dict[tuple[str, str], dict[str, int]] = {}
    if answer is not None:
        want[bg.ALL, bg.ALL] = {**counts(answer["counts"]), "sequences": answer["interval"]["recordings"]}
        for g in answer.get("by") or ():
            want[g["group"], bg.ALL] = {**counts(g), "sequences": g["interval"]["recordings"]}
        for g in answer["by_distance"]:
            want[bg.ALL, g["group"]] = counts(g)
    nothing = dict.fromkeys(("labels", "tp", "fn", "fp", "sequences"), 0)  # metrics also lists places where nothing is selected
    differs = [{"class": place[0], "band": place[1], "metrics": theirs, "budget": mine} for place, theirs in want.items()
               if (mine := {k: ours.get(place, nothing)[k] for k in theirs}) != theirs]
    if answer is None or differs:
        first = f" First difference, class {differs[0]['class']}, distance {differs[0]['band']}: {differs[0]['metrics']} in metrics, {differs[0]['budget']} here." if differs else ""
        raise BudgetMismatch(f"the counts of the error budget are not those of `metrics`, so there is no table.{first} This is a fault of the program, not of your data: "
                             "please report it with this message; `metrics` and `why` are not affected", {"differs": differs[:20]})


# ----------------------------------------------------------------------------------------------------------------------- reading
def _scene(run: Run, rule: str, only: str | None) -> tuple[bg.Scene, list[dict[str, str]]]:
    """The labels, their boxes and the free boxes at the score limit, from ``ws_pairs`` and the membership ``metrics`` just prepared; and what to say about
    them. ``only``: the kind of labels that counts (None: all)."""
    con = run.con
    if run.sensor is not None:
        run.sensor.ensure()  # the camera and radar facts of the set that answers
    con.execute("CREATE OR REPLACE TEMP TABLE bg_frame AS SELECT frame_key, recording_key, label_kind, "
                "dense_rank() OVER (ORDER BY recording_key) - 1 AS rec, row_number() OVER (ORDER BY recording_key, frame_key) - 1 AS frame "
                "FROM (SELECT DISTINCT f.frame_key, f.recording_key, r.label_kind FROM run_frame f LEFT JOIN recording r ON r.recording_key = f.recording_key "
                "WHERE f.link_status = 'ok')" + ("" if only is None else f" WHERE label_kind = {wc._q(only)}"))
    columns = run.views.columns["label_v"]
    fact = lambda name, typ: wc._val(set(columns), name, typ, "l")  # noqa: E731
    con.execute(
        "CREATE OR REPLACE TEMP VIEW bg_row AS SELECT f.rec, f.frame, p.object_key, p.prediction_key, p.score, p.lim, "
        "(p.object_key IS NOT NULL) AS is_label, (p.prediction_key IS NOT NULL) AS is_box, l.who AS label_who, b.who AS box_who, "
        "CASE WHEN p.object_key IS NULL THEN b.class ELSE l.class END AS cls, CASE WHEN p.object_key IS NULL THEN b.distance_m ELSE l.distance_m END AS distance_m, "
        "l.x_m AS lx, l.y_m AS ly, b.x_m AS bx, b.y_m AS by_, b.class AS box_cls "
        "FROM ws_pairs p JOIN bg_frame f ON f.frame_key = p.frame_key LEFT JOIN sel_l l ON l.object_key = p.object_key "
        "LEFT JOIN sel_b b ON b.prediction_key = p.prediction_key WHERE p.object_key IS NULL OR l.object_key IS NOT NULL")
    t = arrow_table(con.sql(
        f"SELECT r.*, {fact('camera_visibility', 'VARCHAR')} AS vis, {fact('radar_points', 'BIGINT')} AS radar, {fact('radar_points_moved', 'BIGINT')} AS radar_moved "
        "FROM bg_row r LEFT JOIN label_v l ON l.object_key = r.object_key WHERE r.is_label OR r.score >= r.lim "
        "ORDER BY r.frame, r.object_key NULLS LAST, r.prediction_key"))
    is_label, is_box = wc._b(t, "is_label") == 1, wc._b(t, "is_box") == 1
    n = is_label.size
    nan, no, none = np.full(n, np.nan), np.zeros(n, dtype=bool), np.full(n, None, dtype=object)
    cls, distance = wc._s(t, "cls"), wc._f(t, "distance_m")
    rows = nb.Rows(  # the columns that the counting needs; the others say "unknown"
        recording=_int(t, "rec"), frame_key=none, object_key=none, prediction_key=none, is_label=is_label, is_box=is_box, score=wc._f(t, "score"),
        label_in=np.where(is_label, wc._b(t, "label_who"), nb.OUT).astype(np.int8), box_in=np.where(is_box, wc._b(t, "box_who"), nb.OUT).astype(np.int8),
        cls=cls, distance=distance, group=none, label_kind=none, label_lane=none, box_lane=none, pos_err=nan, yaw_err=nan, vel_err=nan, limit=wc._f(t, "lim"),
        near_class=no, near_pos=no)
    seen, unseen, camera_note = wc.camera_state(run)
    camera, radar = wc.inputs_seen(wc._s(t, "vis"), distance, wc._f(t, "radar"), wc._f(t, "radar_moved"), wc.limits_of(run, cfg.LIMITS), seen, unseen)
    camera, radar = (np.where(is_label, v, wc.UNKNOWN).astype(np.int8) for v in (camera, radar))
    lidar = _lidar(run)
    scene = bg.Scene(rows, _int(t, "frame"), wc._f(t, "lx"), wc._f(t, "ly"), wc._f(t, "bx"), wc._f(t, "by_"), wc._s(t, "box_cls"), camera, radar,
                     _others(run, rule), _regions(run), _selected(run), lidar, _below(run))
    notes = [] if lidar or not camera_note else [{"level": "warning", "text": camera_note}]
    judged = is_label & (rows.label_in == nb.IN)
    unknown = int((judged & ((camera < 0) | (radar < 0))).sum())
    if unknown and not lidar:
        notes.append({"level": "note", "text": f"for {unknown} of {int(judged.sum())} labels it is not known what the camera or the radar saw: none of them counts as \"the sensors do not see it\""})
    return scene, notes


def _int(t: Any, name: str) -> np.ndarray:
    return np.asarray(t.column(name).to_numpy(zero_copy_only=False), dtype=np.int64)


def _others(run: Run, rule: str) -> bg.Points:
    """Labels that count nowhere (outside the evaluation range or grid, a class or place the model does not support): they are still there."""
    t = arrow_table(run.con.sql(f"SELECT f.frame, l.x_m, l.y_m FROM match m JOIN bg_frame f ON f.frame_key = m.frame_key JOIN sel_l l ON l.object_key = m.object_key "
                                    f"WHERE m.rule_id = {wc._q(rule)} AND m.result IN {NOT_COUNTED}"))
    return bg.Points(_int(t, "frame"), wc._f(t, "x_m"), wc._f(t, "y_m"))


def _regions(run: Run) -> bg.Regions:
    size = lambda name: wc._val(set(run.views.columns["label_v"]), name, "DOUBLE", "l")  # noqa: E731
    t = arrow_table(run.con.sql(f"SELECT f.frame, l.x_m, l.y_m, {size('length_m')} AS length_m, {size('width_m')} AS width_m, {size('yaw_deg')} AS yaw_deg "
                                "FROM label_v l JOIN bg_frame f ON f.frame_key = l.frame_key WHERE l.kind = 'ignore'"))
    return bg.Regions(_int(t, "frame"), *(wc._f(t, c) for c in ("x_m", "y_m", "length_m", "width_m", "yaw_deg")))


def _selected(run: Run) -> bg.Selected:
    """Every sequence, class and distance band with something selected, boxes under the score limit included (``numbers.per_recording``). One row of each is
    enough; the bands get their names where all others get them, so only a distance inside the band is handed over."""
    band = " + ".join(f"(distance_m >= {e!r})::INTEGER" for e in DEFAULT_BANDS if np.isfinite(e))
    t = arrow_table(run.con.sql(f"SELECT rec, cls, min(distance_m) AS distance_m FROM bg_row WHERE (is_label AND label_who) OR (is_box AND box_who) GROUP BY rec, cls, {band}"))
    return bg.Selected(_int(t, "rec"), wc._s(t, "cls"), wc._f(t, "distance_m"))


def _below(run: Run) -> bg.Below:
    """The selected boxes under the score limit in steps of 0.01, counted by the database. The matching took the boxes with the highest scores first, so the
    pairs above a lower limit are the pairs that ``metrics --score`` with this limit has."""
    step = "CASE WHEN round(score * 100) / 100.0 > score THEN round(score * 100) - 1 ELSE round(score * 100) END"
    t = arrow_table(run.con.sql(
        f"SELECT greatest({step} / 100.0, {float(run.lowest_stored)!r}) AS lower, count(*) FILTER (WHERE is_label) AS found, count(*) FILTER (WHERE NOT is_label) AS wrong "
        "FROM bg_row WHERE is_box AND score < lim AND CASE WHEN is_label THEN label_who ELSE box_who END GROUP BY lower ORDER BY lower"))
    return bg.Below(wc._f(t, "lower"), _int(t, "found"), _int(t, "wrong"))


def _lidar(run: Run) -> str:
    """Why the sensor support cannot be told: the run (or the set that was asked for) has a lidar, and only camera and radar are looked at, or no set is
    known. "" = it can."""
    if run.sensor is None:
        return ""
    known = [s for c in (run.sensor.current, run.sensor.own) if (s := c.set or c.model) is not None]
    if not known:
        return "it is not known which sensors this run reads: give it a sensor set (command `sets`)"
    for s in known:
        if s.lidar:
            return f"the sensor set '{s.name}' has a lidar, and the points of the lidar are not looked at yet"
    return ""


__all__ = ["TITLES", "compute"]

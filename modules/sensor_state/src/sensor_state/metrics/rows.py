"""One run (a match set) opened for ``metrics``: the locked connection, the selection tables and the rows of a rule.

The selection is evaluated once on the labels and once on the boxes into two temporary tables (``sel_l``, ``sel_b``); the rows
of every rule then join them to the ``match`` table (METRICS.md section 8: "match first, select afterwards").
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from sensor_state.core.errors import UsageError
from sensor_state.metrics import numbers as nb
from sensor_state.metrics import selection as sel
from sensor_state.metrics.views import create_fact_views, create_views
from sensor_state.questions import ask
from sensor_state.questions.eval_range import NOT_COUNTED, RangeUse, boxes_outside
from sensor_state.sets import Chosen, RunName, SensorFacts, align, describe
from sensor_state.store import open_existing, read_unit
from sensor_state.store.compact import complete_files, copy_note
from sensor_state.store.duckdb_compat import arrow_table, connect
from sensor_state.store.eval_range import Noted, comparable
from sensor_state.store.location import Location
from sensor_state.store.views import view_sql

CUT_S = 10.0  # frames this close to the end (start) of a recording are counted when a fact "in / ago" is used
STATUS_WORDS = {"no_stream": "frames of recordings without a scene stream", "unreadable": "frames whose scene stream could not be read",
                "clock_undecided": "frames whose scene clock could not be fixed", "no_second": "frames with no scene second near them"}
UNKNOWN_GROUP = "(unknown)"
NO_BOX_VALUE = "(false boxes: no value)"
# the rows of the match table that count at all under a rule: those of ``fetch_rows``, and of the counts that must agree with it
_COUNTED = ("FROM match m LEFT JOIN sel_l l ON l.object_key = m.object_key LEFT JOIN sel_b b ON b.prediction_key = m.prediction_key "
            "LEFT JOIN recording r ON r.recording_key = m.recording_key "
            f"WHERE m.rule_id = ? AND m.result NOT IN {NOT_COUNTED} AND (m.object_key IS NULL OR l.object_key IS NOT NULL)")
_LANE = ("CASE WHEN road_place IS NULL THEN NULL WHEN road_place = 'lane' THEN CASE WHEN lane_rel IS NULL THEN NULL "
         "ELSE 'lane' || CAST(lane_rel AS VARCHAR) END ELSE road_place END")


def _f(t: pa.Table, name: str) -> np.ndarray:
    return pc.fill_null(t.column(name).cast(pa.float64()), float("nan")).to_numpy(zero_copy_only=False).astype(np.float64)


def _s(t: pa.Table, name: str) -> np.ndarray:
    return np.asarray(pc.fill_null(t.column(name).cast(pa.string()), "").to_pylist(), dtype=object)


def _tri(t: pa.Table, name: str) -> np.ndarray:
    col = t.column(name)
    return pc.fill_null(col.cast(pa.int8()), -1).to_numpy(zero_copy_only=False).astype(np.int8)


def _shared(t: pa.Table, name: str, missing: str | None = None) -> np.ndarray:
    """The texts of a column with few different values (class, lane, frame ...): one Python object per value, not one per row."""
    parts = [c.cast(pa.string()).dictionary_encode() for c in t.column(name).chunks]  # chunk by chunk: one Arrow text array holds 2 GiB at most
    if not parts:
        return np.zeros(0, dtype=object)
    codes = pa.chunked_array(parts).unify_dictionaries().chunks  # every chunk has the same dictionary now
    values = np.asarray([*codes[0].dictionary.to_pylist(), missing], dtype=object)
    return values[np.concatenate([pc.fill_null(c.indices, len(values) - 1).to_numpy(zero_copy_only=False) for c in codes])]


@dataclass
class Run:
    """A match set with its connection. Build with :func:`open_run`."""

    index: int
    store: str
    match_set_id: str
    run_id: str
    run_name: str
    dataset_version: str
    con: duckdb.DuckDBPyConnection
    match: Mapping[str, Any]
    run: Mapping[str, Any]
    views: sel.Views
    lowest_stored: float
    ranges: RangeUse  # the evaluation range (DR-45)
    notes: list[str] = field(default_factory=list)
    bound: list[sel.Bound] = field(default_factory=list)
    box_defined: bool = True
    by: str = ""
    sensor: SensorFacts | None = None  # None: hand-made tables, whose sensor columns are taken as they are
    version_note: str | None = None  # results folder: these numbers are on another dataset version than the one it works on
    _frames: set[str] | None = None

    # ---------------------------------------------------------------------------------------------------------- rules
    @property
    def rules(self) -> Mapping[str, Mapping[str, Any]]:
        return self.match["rules"]

    def rule_for(self, distance: float, any_class: bool = False) -> str | None:
        """The rule that has this distance (and the class condition). Rules with the same distance and class condition give the
        same pairs (one matching pass), so the first by name order with ``strict`` first is taken."""
        names = sorted(self.rules, key=lambda n: (n != "strict", n))
        for n in names:
            r = self.rules[n]
            if abs(float(r["distance_m"]) - float(distance)) < 1e-9 and bool(r["same_class"]) != any_class:
                return n
        return None

    def distances(self) -> list[float]:
        return sorted({float(r["distance_m"]) for r in self.rules.values() if r["same_class"]})

    def main_rule(self) -> str:
        return "strict" if "strict" in self.rules else sorted(self.rules)[0]

    def release_rule(self) -> Mapping[str, Any]:
        return self.rules[self.main_rule()]

    def limit_spec(self) -> tuple[float, dict[str, float]]:
        """The default score limit and the limit per class of the release rule (never below the lowest stored score)."""
        r = self.release_rule()
        base = r.get("score_min")
        return (self.lowest_stored if base is None else float(base)), {str(k): float(v) for k, v in (r.get("by_class") or {}).items()}

    # ------------------------------------------------------------------------------------------------------ selection
    def prepare(self, bound: Sequence[sel.Bound], by: str = "") -> None:
        """Evaluate the selection on all labels and all boxes into temporary tables."""
        self.bound = list(bound)
        self.box_defined = all(b.fact_kind != sel.LABEL_ONLY for b in bound)
        self.by = by
        who = sel.combine(bound)
        if self.sensor is not None:
            self.sensor.ensure(f"{who} {by}")
        lab_cols = self.views.columns["label_v"]
        box_cols = self.views.columns["box_v"]
        grp_l = f"CAST({_ident(by)} AS VARCHAR)" if by and by not in ("distance",) else "CAST(NULL AS VARCHAR)"
        grp_b = grp_l if by in box_cols else "CAST(NULL AS VARCHAR)"
        lane = _LANE if {"road_place", "lane_rel"} <= set(lab_cols) else "CAST(NULL AS VARCHAR)"
        lane_b = _LANE if {"road_place", "lane_rel"} <= set(box_cols) else "CAST(NULL AS VARCHAR)"
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE sel_l AS SELECT object_key, frame_key, class, distance_m, x_m, y_m, "
                         f"({who}) AS who, {grp_l} AS grp, {lane} AS lane FROM label_v WHERE kind = 'object'")
        bwho = who if self.box_defined else "CAST(NULL AS BOOLEAN)"
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE sel_b AS SELECT prediction_key, frame_key, class, distance_m, x_m, y_m, score, "
                         f"({bwho}) AS who, {grp_b} AS grp, {lane_b} AS lane FROM box_v")

    # --------------------------------------------------------------------------------------------------------- frames
    def evaluated_frames(self) -> set[str]:
        if self._frames is None:
            self._frames = {r[0] for r in self.con.execute("SELECT frame_key FROM run_frame WHERE link_status = 'ok'").fetchall()}
        return self._frames

    def recordings(self) -> list[str]:
        return sorted(r[0] for r in self.con.execute("SELECT DISTINCT recording_key FROM run_frame").fetchall())

    def _keep_frames(self, frames: Collection[str]) -> None:
        self.con.execute("CREATE OR REPLACE TEMP TABLE keep_frames(frame_key VARCHAR)")
        if frames:
            self.con.execute("INSERT INTO keep_frames SELECT unnest(?::VARCHAR[])", [sorted(frames)])  # one statement: a row each takes seconds

    def count_frames(self, scene: Sequence[sel.Bound], frames: set[str] | None = None) -> dict[str | None, int]:
        """Evaluated frames where every scene part is true, per label kind (None = the kinds of recordings that give none)."""
        cond = sel.combine(scene) if scene else "TRUE"
        self._keep_frames(frames or ())
        restrict = "AND f.frame_key IN (SELECT frame_key FROM keep_frames)" if frames is not None else ""
        rows = self.con.execute(f"SELECT f.label_kind, count(*) FROM frame_v f WHERE f.frame_key IN "
                                f"(SELECT frame_key FROM run_frame WHERE link_status = 'ok') AND ({cond}) IS TRUE {restrict} "
                                "GROUP BY f.label_kind").fetchall()
        return {r[0]: int(r[1]) for r in rows}

    def scene_status(self, scene: Sequence[sel.Bound]) -> list[dict[str, Any]]:
        """For each scene part: how many recordings of the run have frames where it is true, false, unknown."""
        out = []
        for b in scene:
            cond = f"({b.part.text}\n)"
            r = self.con.execute(
                "SELECT count(DISTINCT recording_key), "
                f"count(DISTINCT recording_key) FILTER (WHERE {cond} IS TRUE), "
                f"count(DISTINCT recording_key) FILTER (WHERE {cond} IS NULL), count(*) FILTER (WHERE {cond} IS TRUE), "
                f"count(*) FILTER (WHERE {cond} IS FALSE), count(*) FILTER (WHERE {cond} IS NULL) "
                "FROM frame_v WHERE frame_key IN (SELECT frame_key FROM run_frame WHERE link_status = 'ok')").fetchall()[0]
            out.append({"part": b.part.label, "recordings": int(r[0]), "recordings_true": int(r[1]), "recordings_unknown": int(r[2]),
                        "frames_true": int(r[3]), "frames_false": int(r[4]), "frames_unknown": int(r[5])})
        return out

    def second_notes(self, bound: Sequence[sel.Bound]) -> list[str]:
        """What a reader must know when the selection uses a fact per second (``*_in_s``, ``*_ago_s``): in how many evaluated frames
        the facts per second are not available (and why, in words), and how many frames are cut off by the end (``_in_s``) or the
        start (``_ago_s``) of the recording, because there the value 60 can mean "none inside this recording"."""
        cols = self.views.columns["frame_v"]
        used = [c for c in sel.LATER_COLUMNS if c in cols and any(sel.mentions(b.part.text, (c,)) for b in bound)]
        if not used:
            return []
        ok = "frame_key IN (SELECT frame_key FROM run_frame WHERE link_status = 'ok')"
        out: list[str] = []
        def count(sql: str) -> int:
            return int(self.con.execute(sql).fetchall()[0][0])

        total = count(f"SELECT count(*) FROM frame_v WHERE {ok}")
        if "scene_reason" in cols:
            rows = self.con.execute(f"SELECT scene_reason, count(*) FROM frame_v WHERE {ok} AND scene_reason IS DISTINCT FROM 'ok' "
                                    "GROUP BY scene_reason ORDER BY 2 DESC").fetchall()
            if rows:
                why = ", ".join(f"{n} {STATUS_WORDS.get(str(k), str(k))}" for k, n in rows)
                out.append(f"facts per second are not available in {sum(int(n) for _, n in rows)} of {total} evaluated frames ({why}); "
                           f"{', '.join(used)} is unknown there")
        if any(c.endswith("_in_s") or c == "recording_left_s" for c in used) and "recording_left_s" in cols:
            n = count(f"SELECT count(*) FROM frame_v WHERE {ok} AND recording_left_s < {CUT_S}")
            out.append(f"{n} frames are less than {CUT_S:g} s before the recording ends: an approach cut off there counts as \"not approaching\" "
                       "(60 means 60 s or more, or none inside this recording)")
        if any(c.endswith("_ago_s") for c in used):
            n = count("SELECT count(*) FROM (SELECT frame_key, frame_time_ns - min(frame_time_ns) OVER (PARTITION BY recording_key) AS since "
                      f"FROM frame_v) WHERE {ok} AND since < {CUT_S * 1e9:.0f}")
            out.append(f"{n} frames are less than {CUT_S:g} s after the recording starts: what happened before it is not known there "
                       "(60 means 60 s or more, or none since the start)")
        return out

    def frame_info(self, frame_keys: Sequence[str]) -> dict[str, tuple[int | None, int | None]]:
        if not frame_keys:
            return {}
        self.con.execute("CREATE OR REPLACE TEMP TABLE want_frames(frame_key VARCHAR)")
        self.con.executemany("INSERT INTO want_frames VALUES (?)", [[k] for k in sorted(set(frame_keys))])
        r = self.con.execute("SELECT frame_key, frame_index, frame_time_ns FROM frame WHERE frame_key IN (SELECT frame_key FROM want_frames)").fetchall()
        return {a: (b, c) for a, b, c in r}

    # ----------------------------------------------------------------------------------------------------------- rows
    def label_keys(self, rule_id: str, frames: Collection[str]) -> set[str]:
        """The labels of these frames the run supports: what :meth:`fetch_rows` has as labels, without reading the rows. After :meth:`prepare`."""
        self._keep_frames(frames)
        return {r[0] for r in self.con.execute(f"SELECT m.object_key {_COUNTED} AND m.object_key IS NOT NULL AND m.frame_key IN (SELECT frame_key FROM keep_frames)", [rule_id]).fetchall()}

    def false_outside(self, rule_id: str, frames: Collection[str], outside: str, cut: float) -> int:
        """How many boxes without a label in these frames meet ``outside`` (:func:`shared_borders`), from the score ``cut`` on."""
        self._keep_frames(frames)
        return int(self.con.execute(f"SELECT count(*) {_COUNTED} AND m.object_key IS NULL AND m.score >= ? AND m.frame_key IN (SELECT frame_key FROM keep_frames) "
                                    f"AND m.prediction_key IN (SELECT prediction_key FROM box_v WHERE {outside})", [rule_id, cut]).fetchall()[0][0])

    def count_rows(self, rule_id: str, cut: float) -> dict[str | None, tuple[int, int]]:
        """Label kind -> (labels, boxes from the score ``cut`` on) of the run alone, before anything is left out for another run."""
        return {k: (int(a), int(b)) for k, a, b in self.con.execute(
            f"SELECT r.label_kind, count(m.object_key), count(m.prediction_key) FILTER (WHERE m.score >= ?) {_COUNTED} GROUP BY r.label_kind", [cut, rule_id]).fetchall()}

    def boxes_where(self, condition: str | None) -> set[str]:
        return set() if condition is None else {str(k[0]) for k in self.con.execute(f"SELECT prediction_key FROM box_v WHERE {condition}").fetchall()}

    def fetch_rows(self, rule_id: str, rec_index: Mapping[str, int], limit: float | None, cut: float,
                   bands: Sequence[float] = ask.DEFAULT_BANDS, spec: tuple[float, Mapping[str, float]] | None = None, *, near: bool = True) -> nb.Rows:
        """The rows of one rule with the selection joined. ``limit``: one score limit for everything, or None for the limit
        of the release rule by class (or ``spec``: a default and a limit per class, e.g. of the other run). ``cut``: boxes under it are dropped (see :func:`numbers.apply_cut`).
        ``near=False``: without the search behind "why missed" (``near_class`` and ``near_pos`` stay False), for the other distances of AP."""
        own = lambda c: f"CASE WHEN m.object_key IS NOT NULL THEN l.{c} ELSE b.{c} END AS {c}"  # noqa: E731  of the label, or of the box of a row without label
        t = arrow_table(self.con.sql(
            "SELECT m.recording_key, m.frame_key, m.object_key, m.prediction_key, m.score, m.x_error_m, m.y_error_m, m.yaw_error_deg, "
            "m.vx_error_m_s, m.vy_error_m_s, l.who AS lwho, l.lane AS llane, b.who AS bwho, b.lane AS blane, r.label_kind, "
            f"{own('class')}, {own('distance_m')}, {own('grp')} "
            f"{_COUNTED} "
            "ORDER BY m.recording_key, m.frame_key, m.object_key, m.prediction_key", params=[rule_id]))
        n = t.num_rows
        okey, pkey = _s(t, "object_key"), _s(t, "prediction_key")
        is_label, is_box = okey != "", pkey != ""
        lwho, bwho = _tri(t, "lwho"), _tri(t, "bwho")
        label_in = np.where(is_label, lwho, nb.OUT).astype(np.int8)
        box_in = np.where(is_box, bwho, nb.OUT).astype(np.int8)
        cls, dist = _shared(t, "class"), _f(t, "distance_m")
        if self.by == "distance":
            group = band_names(dist, bands)
        elif self.by:
            group = _shared(t, "grp", "")
            blank = group == ""
            group[blank] = UNKNOWN_GROUP
            if self.by not in self.views.columns["box_v"]:
                group[blank & ~is_label] = NO_BOX_VALUE
        else:
            group = np.full(n, "", dtype=object)
        rec = np.asarray([rec_index[k] for k in _shared(t, "recording_key", "").tolist()], dtype=np.int64)
        rows = nb.Rows(
            recording=rec, frame_key=_shared(t, "frame_key", ""), object_key=okey, prediction_key=pkey, is_label=is_label, is_box=is_box,
            score=_f(t, "score"), label_in=label_in, box_in=box_in, cls=cls, distance=dist, group=group,
            label_kind=_shared(t, "label_kind"),
            label_lane=nb.blank(_shared(t, "llane"), ~is_label),
            box_lane=nb.blank(_shared(t, "blane"), ~is_box),
            pos_err=np.hypot(_f(t, "x_error_m"), _f(t, "y_error_m")), yaw_err=np.abs(_f(t, "yaw_error_deg")),
            vel_err=np.hypot(_f(t, "vx_error_m_s"), _f(t, "vy_error_m_s")), limit=np.zeros(n),
            near_class=np.zeros(n, dtype=bool), near_pos=np.zeros(n, dtype=bool))
        del t  # the same values once more
        rows = nb.apply_cut(rows, cut)
        if limit is not None:
            lim = np.full(rows.n, float(limit))
        else:
            default, by_class = spec or self.limit_spec()
            lim = nb.limit_for(rows.cls, default, by_class, cut)
        rows = rows.replace(limit=np.maximum(lim, cut) if rows.n else lim)
        return rows.replace(**self._near(rule_id, rows, cut)) if near else rows

    def _near(self, rule_id: str, rows: nb.Rows, cut: float) -> dict[str, np.ndarray]:
        """Why-missed helper: for each label inside, is there a box of another class within 2 m, of its class within 4 m.
        Boxes outside the evaluation range count nowhere, so they explain nothing either."""
        flags = {k: np.zeros(rows.n, dtype=bool) for k in ("near_class", "near_pos")}
        need = rows.is_label & (rows.label_in == nb.IN) & ~rows.is_box
        if not need.any():
            return flags
        r = self.con.execute(
            f"SELECT l.object_key, bool_or(b.class <> l.class AND sqrt((b.x_m - l.x_m)^2 + (b.y_m - l.y_m)^2) <= {nb.WHY_CLASS_M}), "
            f"bool_or(b.class = l.class AND sqrt((b.x_m - l.x_m)^2 + (b.y_m - l.y_m)^2) <= {nb.WHY_POSITION_M}) "
            "FROM match m JOIN sel_l l ON l.object_key = m.object_key JOIN sel_b b ON b.frame_key = l.frame_key "
            "WHERE m.rule_id = ? AND l.who IS TRUE AND (m.prediction_key IS NULL OR m.score < ?) AND b.score >= ? "  # only labels without a box
            f"AND b.prediction_key NOT IN {boxes_outside(rule_id)} GROUP BY l.object_key", [rule_id, cut, cut]).fetchall()
        known = {k: (bool(a), bool(b)) for k, a, b in r}
        for i, k in zip(np.flatnonzero(need).tolist(), rows.object_key[need].tolist(), strict=True):
            flags["near_class"][i], flags["near_pos"][i] = known.get(k, (False, False))
        return flags


    def wrong_class(self, rows: nb.Rows, distance: float) -> tuple[np.ndarray, np.ndarray]:
        """(labels, boxes), one flag per row: the object was found, but as another class. A label without a hit and a box that counts as false belong
        together when their classes differ and the box is at most ``distance`` away; nearest first, each once. As the Sensor Player counts it."""
        missed = np.flatnonzero(rows.is_label & ~nb.hits(rows))
        free = np.flatnonzero(~rows.is_label & rows.is_box & (rows.score >= rows.limit))
        label, box = np.zeros(rows.n, dtype=bool), np.zeros(rows.n, dtype=bool)
        if not len(missed) or not len(free):
            return label, box
        for name, idx, keys in (("wc_label", missed, rows.object_key), ("wc_box", free, rows.prediction_key)):
            self.con.register(name, pa.table({"i": pa.array(idx, pa.int64()), "k": pa.array(keys[idx].tolist(), pa.string())}))
        try:
            found = self.con.execute(
                "SELECT w.i, v.i FROM wc_label w JOIN sel_l l ON l.object_key = w.k JOIN sel_b b ON b.frame_key = l.frame_key AND b.class <> l.class "
                "JOIN wc_box v ON v.k = b.prediction_key WHERE sqrt((b.x_m - l.x_m)^2 + (b.y_m - l.y_m)^2) <= ? "
                "ORDER BY sqrt((b.x_m - l.x_m)^2 + (b.y_m - l.y_m)^2), w.k, v.k", [distance]).fetchall()
        finally:
            for name in ("wc_label", "wc_box"):
                self.con.unregister(name)
        for a, b in found:
            if not label[a] and not box[b]:
                label[a] = box[b] = True
        return label, box


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def band_names(distance: np.ndarray, bands: Sequence[float]) -> np.ndarray:
    """The band of each distance. A distance outside the bands (or unknown) is NOT put into the first or last band."""
    edges = np.asarray(bands, dtype=np.float64)
    names = [f"{edges[i]:g}-{'inf' if np.isinf(edges[i + 1]) else format(edges[i + 1], 'g')}" for i in range(len(edges) - 1)]
    idx = np.searchsorted(edges, np.nan_to_num(distance, nan=-1.0), side="right") - 1
    outside = ~np.isfinite(distance) | (distance < edges[0]) | (distance >= edges[-1])
    label = f"outside {edges[0]:g}-{'inf' if np.isinf(edges[-1]) else format(edges[-1], 'g')} m"
    return np.asarray([label if o else names[i] for o, i in zip(outside.tolist(), idx.tolist(), strict=True)], dtype=object)


def shared_borders(runs: Sequence[Run]) -> str | None:
    """Runs are compared on what ALL models support: the labels (a label outside the range or class list of a model is ``not_supported`` for it) and
    the boxes. A model with a wider range, or more classes, delivers boxes where another cannot: without a label there they would count as false boxes
    for the wider model only. Returns the condition on ``box_v`` for a box outside the shared range or the shared classes (a limit that one run does not
    know is taken from the others); None: no run knows a limit."""
    lims = [dict(r.run.get("limits") or {}) for r in runs]
    conds: list[str] = []
    for name, col, op, pick in (("range_x_min_m", "x_m", "<", max), ("range_x_max_m", "x_m", ">", min), ("range_y_min_m", "y_m", "<", max), ("range_y_max_m", "y_m", ">", min)):
        known = [float(x[name]) for x in lims if x.get(name) is not None]
        if known:
            conds.append(f"{col} {op} {pick(known)!r}")
    lists = [set(map(str, x["classes"])) for x in lims if x.get("classes") is not None]
    if lists:
        shared = set.intersection(*lists)
        conds.append("class NOT IN (" + ", ".join("'" + c.replace("'", "''") + "'" for c in sorted(shared)) + ")" if shared else "TRUE")
    return " OR ".join(f"({c})" for c in conds) or None


def outside_shared(runs: Sequence[Run]) -> list[set[str]]:
    """Per run, the keys of the boxes outside what all of them support (:func:`shared_borders`)."""
    borders = shared_borders(runs)
    return [r.boxes_where(borders) for r in runs]


def make_run(con: duckdb.DuckDBPyConnection, *, index: int, store: str | Location, match_set_id: str, run_id: str, run_name: str, dataset_version: str,
             match: Mapping[str, Any], run: Mapping[str, Any], lock_folder: str | Sequence[str] | None, notes: Sequence[str] = (), sensor: SensorFacts | None = None,
             version_note: str | None = None, ranges: RangeUse | None = None) -> Run:
    """A :class:`Run` over a connection that already has the tables of the store (``objects``, ``frame``, ``recording``,
    ``prediction``, ``prediction_path``, ``run_frame``, ``match``): the views are made, then the connection is locked to
    ``lock_folder`` (one or several; None: not locked, for connections that hold only in-memory tables)."""
    views = create_views(con)
    if lock_folder is not None:
        sel.lock(con, *([lock_folder] if isinstance(lock_folder, str) else lock_folder))
    low = run.get("limits", {}).get("score_min")
    if low is None:
        low = float(con.execute("SELECT min(score) FROM prediction").fetchall()[0][0])
    return Run(index, str(store), match_set_id, run_id, run_name, dataset_version, con, match, run, views, float(low), ranges or RangeUse.of(con, match, Noted(None)), [*notes, *views.notes], sensor=sensor,
               version_note=version_note)


def open_run(store: str | Location, match_set_id: str | None, index: int = 0, sensor_set: str | None = None) -> Run:
    """Open a match set: the dataset views and run views of ``questions.ask.connect``, then ours, then lock the connection. The sensor
    columns are those of the run's own set (or ``sensor_set``) once ``run.sensor.ensure()`` was called."""
    loc = open_existing(store)
    if not loc.is_local:
        raise UsageError("metrics reads stores in a local folder only (version 1)")
    con, info, notes = ask.connect(store, match_set_id, sensor_set)
    return make_run(con, index=index, version_note=info["version_note"], store=store, match_set_id=info["match_set_id"], run_id=info["match"]["run_id"],
                    run_name=str(info["run"].get("run_name", "")), dataset_version=info["dataset_version"], match=info["match"], run=info["run"],
                    lock_folder=loc.roots, notes=notes, sensor=info["sensor"], ranges=info["range"])


def open_runs(store: str | Location, match_sets: Sequence[str | None], sensor_set: str | None = None) -> list[Run]:
    """One match set, or several to compare: then all were made within the same evaluation range, or :class:`RangesDiffer` says what to match first (DR-45)."""
    if len(match_sets) < 2:
        return [open_run(store, m, k, sensor_set) for k, m in enumerate(match_sets)]
    named = [str(m) for m in match_sets]
    out = [open_run(store, m, k, sensor_set) for k, m in enumerate(comparable(open_existing(store), named))]
    for run, name in zip(out, named, strict=True):
        run.ranges.to_compare = run.match_set_id != name
    return out


@dataclass(frozen=True)
class Picked:
    """The sensor set that chose the objects of an answer, and how the answer says it."""

    runs: Sequence[Run]
    pick: Chosen | None
    asked: str | None

    def describe(self) -> dict[str, Any] | None:
        """The field ``sensor_set`` (None: hand-made tables). Call it last: computing a set can add notes."""
        facts = [r.sensor for r in self.runs if r.sensor is not None]
        if self.pick is None or not facts:
            return None
        return describe(facts, self.pick, [RunName(r.index, r.run_id, r.run_name) for r in self.runs], self.asked)

    def show_own(self) -> None:
        """Several runs, after the objects are chosen: every run shows its own set, for the causes of ``why``."""
        for r in self.runs:
            if r.sensor is not None:
                if len(self.runs) > 1:
                    r.sensor.select(r.sensor.own)
                r.sensor.ensure()


def pick_set(runs: Sequence[Run], asked: str | None) -> Picked:
    """One set chooses the objects of every run: ``asked``, else the first run's own (DR-36)."""
    facts = [r.sensor for r in runs if r.sensor is not None]
    return Picked(runs, align(facts, asked) if facts and len(facts) == len(runs) else None, asked)


def has_match_set(store: str | Location) -> bool:
    """True when the store holds at least one match set (a run that was matched)."""
    return read_unit(open_existing(store), "match", None) is not None


@dataclass
class Facts:
    """A store without a run, opened for a complete SELECT on facts: ``label_v``, ``frame_v``, ``recording_scene`` and the dataset tables."""

    store: str
    dataset_version: str
    con: duckdb.DuckDBPyConnection
    views: sel.Views
    sensor: SensorFacts
    notes: tuple[str, ...] = ()
    manifest: Mapping[str, Any] = field(default_factory=dict)


def open_facts(store: str | Location, version: str | None = None, *, lock_it: bool = True, sensor_set: str | None = None) -> Facts:
    """The dataset views of the newest (or the given) dataset version, without any run. ``lock_it=False`` for a writer (export)."""
    loc = open_existing(store)
    if not loc.is_local:
        raise UsageError("metrics reads stores in a local folder only (version 1)")
    unit = read_unit(loc, "dataset", version)
    if unit is None:
        raise UsageError("there is no finished dataset version in this store: build first")
    vid, manifest = unit
    con = connect()
    for sql in view_sql(loc, manifest, "duckdb", complete_files(loc, vid, manifest)).values():
        con.execute(sql)
    sensor = SensorFacts(con, loc, manifest, None, sensor_set)
    views = create_fact_views(con)
    if lock_it:
        sel.lock(con, *loc.roots)
    note = copy_note(loc, vid, manifest)
    return Facts(str(store), vid, con, views, sensor, (note,) if note else (), manifest)

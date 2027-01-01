"""WHY a miss is a miss, WHY a false box is false: every missed object and every false box gets exactly ONE cause (BACKLOG W47 D4).

The checks run in a fixed order (``why_config.CAUSES``, explained in ``docs/WHY.md``); the first that fits decides. Facts that are not
known never decide: an unknown makes a check "does not fit" and, if nothing else fits, the cause ``unknown_inputs`` or ``unexplained``
("cannot be said"). Nothing is guessed.

The input is a table of pairs, the same shape the weak spot finder and the metrics use (``recording_key, frame_key, object_key,
prediction_key, score, lim``: one row per label with its box or without, one per box without a label; ``lim`` = the score limit of the
row). SQL (DuckDB) finds the neighbours and the earlier frames of a track; the order of the checks is plain numpy, so a test can read
it. Points inside predicted boxes are not stored today: :func:`box_points` is the one place where they would come in.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sensor_state.metrics import why_config as cfg
from sensor_state.metrics.rows import Run
from sensor_state.store.duckdb_compat import arrow_table

UNKNOWN = -1


def _f(t: Any, name: str) -> np.ndarray:
    """A float column; NULL becomes NaN."""
    return np.asarray(t.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)


def _s(t: Any, name: str) -> np.ndarray:
    return np.asarray(t.column(name).to_pylist(), dtype=object)


def _b(t: Any, name: str) -> np.ndarray:
    """A yes/no column as int8: 1, 0 or -1 (unknown)."""
    return np.asarray([UNKNOWN if v is None else int(bool(v)) for v in t.column(name).to_pylist()], dtype=np.int8)


@dataclass
class Classified:
    """One kind (misses or false boxes): per row its key, its cause and what is needed to write the reason in words."""

    kind: str
    key: np.ndarray            # object_key (misses) or prediction_key (false boxes)
    recording: np.ndarray
    frame_key: np.ndarray
    frame_index: np.ndarray    # float, NaN = unknown
    frame_time_ns: np.ndarray  # float, NaN = unknown
    cls: np.ndarray
    distance: np.ndarray
    score: np.ndarray          # score of the box (a miss: of the box it has, if any)
    who: np.ndarray            # int8 membership of the selection: 1 inside, 0 outside, -1 unknown
    label_kind: np.ndarray
    cause: np.ndarray          # object: id of the cause
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.key.size)

    def detail(self, i: int) -> str:
        return _detail(self, i)


# ---------------------------------------------------------------------------------------------------------------------- the pieces
def _cols(run: Run, view: str) -> set[str]:
    return set(run.views.columns.get(view, {}))


def _val(cols: set[str], name: str, typ: str, alias: str) -> str:
    return f"{alias}.{name}" if name in cols else f"CAST(NULL AS {typ})"


def box_points(run: Run) -> tuple[str, str]:
    """SQL of the lidar points and the radar points inside a PREDICTED box, as (lidar, radar). Today the boxes carry none, so both are NULL
    and "real object without a label" cannot be told from "nothing there". When ``box_v`` gets the columns ``lidar_points`` and
    ``radar_points`` they are used here without any other change."""
    cols = _cols(run, "box_v")
    return _val(cols, "lidar_points", "BIGINT", "b"), _val(cols, "radar_points", "BIGINT", "b")


def have_box_points(run: Run) -> bool:
    """True when predicted boxes carry lidar or radar points (not the case today)."""
    cols = _cols(run, "box_v")
    return "lidar_points" in cols or "radar_points" in cols


def _class_table(classes: Mapping[str, Mapping[str, float]], names: np.ndarray, key: str, default: float) -> np.ndarray:
    out = np.full(names.size, default, dtype=np.float64)
    for c in {str(x) for x in names.tolist() if x is not None}:
        v = classes.get(c, {}).get(key)
        if v is not None:
            out[np.asarray([x == c for x in names.tolist()], dtype=bool)] = v
    return out


# -------------------------------------------------------------------------------------------------------------------- the misses
def classify_misses(run: Run, pairs: str, limits: Mapping[str, float], classes: Mapping[str, Mapping[str, float]], *, selection: bool,
                    label_kind: str | None = None, only: np.ndarray | None = None, camera_known: bool = True, unseen_known: bool = True) -> Classified:
    """The cause of every label of ``pairs`` that was not found (its box is missing or under the score limit). ``camera_known``: the camera facts
    describe the cameras the model reads (see :func:`camera_state`); when not, what the model's camera sees is unknown;
    ``unseen_known`` False: "seen" is known, "outside" and "hidden" are not. ``selection``: use the
    membership of ``sel_l`` (the run was prepared with a selection); otherwise every label is inside. ``label_kind``: only labels of
    this kind (None: all). ``only``: an array of object keys to keep (two runs: the labels both support)."""
    con = run.con
    lc = _cols(run, "label_v")
    who = "s.who" if selection else "CAST(TRUE AS BOOLEAN)"
    join_sel = "LEFT JOIN sel_l s ON s.object_key = p.object_key" if selection else ""
    kind_sql = f"AND l.label_kind IS NOT DISTINCT FROM {_q(label_kind)}" if label_kind is not None and "label_kind" in lc else ""
    # "is the label right" asks for any stored point at the object: lidar and every radar as built, whatever the sensor set leaves out
    radar_ref, moved_ref = _val(lc, "radar_points", "BIGINT", "l"), _val(lc, "radar_points_moved", "BIGINT", "l")
    lidar, join_ref = _val(lc, "lidar_points", "BIGINT", "l"), ""
    if run.sensor is not None and run.sensor.built.has("object_lidar"):
        lidar, join_ref = "lr.lidar_points", "LEFT JOIN object_lidar lr ON lr.object_key = p.object_key"
    if run.sensor is not None and run.sensor.built.has("object_radar"):
        radar_ref, moved_ref = "rr.radar_points", "rr.radar_points_moved"
        join_ref += " LEFT JOIN object_radar rr ON rr.object_key = p.object_key"
    con.execute(
        "CREATE OR REPLACE TEMP TABLE why_m AS SELECT p.object_key, p.recording_key, p.frame_key, p.prediction_key, p.score, p.lim, "
        "(p.prediction_key IS NOT NULL AND p.score >= p.lim) AS hit, l.class AS cls, l.x_m, l.y_m, l.distance_m, "
        f"{_val(lc, 'length_m', 'DOUBLE', 'l')} AS length_m, {_val(lc, 'width_m', 'DOUBLE', 'l')} AS width_m, "
        f"{_val(lc, 'track_key', 'VARCHAR', 'l')} AS track_key, {_val(lc, 'frame_time_ns', 'BIGINT', 'l')} AS t, "
        f"{_val(lc, 'frame_index', 'BIGINT', 'l')} AS frame_index, {_val(lc, 'label_kind', 'VARCHAR', 'l')} AS label_kind, "
        f"{_val(lc, 'camera_visibility', 'VARCHAR', 'l')} AS vis, {_val(lc, 'radar_points', 'BIGINT', 'l')} AS radar, "
        f"{_val(lc, 'radar_points_moved', 'BIGINT', 'l')} AS radar_moved, {lidar} AS lidar, "
        f"{radar_ref} AS radar_ref, {moved_ref} AS radar_moved_ref, "
        f"{_val(lc, 'track_age_s', 'DOUBLE', 'l')} AS track_age_s, {who} AS who "
        f"FROM {pairs} p JOIN label_v l ON l.object_key = p.object_key AND l.kind = 'object' {join_sel} {join_ref} "
        f"WHERE p.object_key IS NOT NULL {kind_sql}")
    con.execute("CREATE OR REPLACE TEMP TABLE why_hl AS SELECT track_key, t FROM why_m WHERE hit AND track_key IS NOT NULL AND t IS NOT NULL")
    con.execute("CREATE OR REPLACE TEMP TABLE why_rec AS SELECT recording_key, min(frame_time_ns) AS t0, min(frame_index) AS i0, max(frame_index) AS i1 "
                "FROM frame GROUP BY 1")
    con.execute("CREATE OR REPLACE TEMP TABLE why_trk AS SELECT track_key, count(*) AS n FROM label_v WHERE kind = 'object' AND track_key IS NOT NULL GROUP BY 1")
    _boxes(run, pairs)
    d = "sqrt((b.x_m - m.x_m)^2 + (b.y_m - m.y_m)^2)"
    near = (f"CREATE OR REPLACE TEMP TABLE why_near AS SELECT object_key, bool_or(cls_b <> cls AND owner IS NULL AND d <= {limits['class_m']!r}) AS other_class, "
            f"min(d) FILTER (WHERE cls_b = cls AND d <= {limits['place_m']!r}) AS d_near, "
            f"arg_min(owner IS NOT NULL, d) FILTER (WHERE cls_b = cls AND d <= {limits['place_m']!r}) AS merged, "
            f"arg_min(b_x - x_m, d) FILTER (WHERE cls_b = cls AND d <= {limits['place_m']!r}) AS dx, "
            f"arg_min(b_y - y_m, d) FILTER (WHERE cls_b = cls AND d <= {limits['place_m']!r}) AS dy "
            f"FROM (SELECT m.object_key, m.cls, m.x_m, m.y_m, b.cls AS cls_b, b.owner, b.x_m AS b_x, b.y_m AS b_y, {d} AS d FROM why_m m "
            "JOIN why_box b ON b.frame_key = m.frame_key AND b.recording_key = m.recording_key WHERE NOT m.hit AND m.prediction_key IS NULL) GROUP BY object_key")
    con.execute(near)
    con.execute("CREATE OR REPLACE TEMP TABLE why_prev AS SELECT m.object_key, (m.t - h.t) / 1e9 AS ago_s FROM (SELECT * FROM why_m WHERE NOT hit) m "
                "ASOF LEFT JOIN why_hl h ON m.track_key = h.track_key AND m.t > h.t")
    t = arrow_table(con.sql(
        "SELECT m.*, (m.t - r.t0) / 1e9 AS since_start_s, r.i0, r.i1, k.n AS track_n, pr.ago_s, nb.other_class, nb.d_near, nb.merged, nb.dx, nb.dy "
        "FROM why_m m LEFT JOIN why_rec r ON r.recording_key = m.recording_key LEFT JOIN why_trk k ON k.track_key = m.track_key "
        "LEFT JOIN why_prev pr ON pr.object_key = m.object_key LEFT JOIN why_near nb ON nb.object_key = m.object_key "
        "WHERE NOT m.hit ORDER BY m.object_key"))
    keys = _s(t, "object_key")
    keep = np.ones(keys.size, dtype=bool) if only is None else np.isin(keys.astype(str), only)
    ex: dict[str, np.ndarray] = {n: _f(t, n) for n in ("x_m", "y_m", "length_m", "width_m", "radar", "radar_moved", "radar_ref", "radar_moved_ref", "lidar", "track_age_s", "since_start_s", "i0", "i1",
                                                        "track_n", "ago_s", "d_near", "dx", "dy", "lim")}
    ex["vis"] = _s(t, "vis")
    ex["has_box"] = np.asarray([p is not None for p in t.column("prediction_key").to_pylist()], dtype=bool)
    ex["other_class"] = _b(t, "other_class")
    ex["merged"] = _b(t, "merged")
    cls = _s(t, "cls")
    out = Classified("misses", keys, _s(t, "recording_key"), _s(t, "frame_key"), _f(t, "frame_index"), _f(t, "t"), cls, _f(t, "distance_m"), _f(t, "score"),
                     _b(t, "who"), _s(t, "label_kind"), np.empty(keys.size, dtype=object), ex)
    out.cause = _decide_misses(out, limits, classes, _f(t, "frame_index"), camera_known, unseen_known)
    return _take(out, keep) if not keep.all() else out


def inputs_seen(vis: np.ndarray, distance: np.ndarray, radar_points: np.ndarray, radar_moved: np.ndarray, lim: Mapping[str, float], camera_known: bool = True,
                unseen_known: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """What the model's inputs had of each label (camera and radar; the lidar is only a reference): (the camera sees it, the radar has enough points), as int8
    1 yes, 0 no, -1 unknown. ``camera_known``, ``unseen_known``: :func:`camera_state`; beyond ``camera_range_m`` the camera sees nothing."""
    sees = np.full(vis.size, UNKNOWN, dtype=np.int8)
    if camera_known:  # the facts were built for the cameras the model reads; otherwise only the range says something
        sees[np.isin(vis, ("visible", "partly_visible"))] = 1
        if unseen_known:
            sees[np.isin(vis, ("hidden_by_traffic", "outside_view"))] = 0
    sees[np.isfinite(distance) & (distance > lim["camera_range_m"])] = 0
    # radar: the points as counted and the points moved with the object. Known "has" when either reaches the minimum; known "has not" only when BOTH are
    # known and both are below it; a missing count never makes "none".
    most = np.fmax(radar_points, radar_moved)  # fmax ignores a NaN: the larger known count
    radar = np.full(vis.size, UNKNOWN, dtype=np.int8)
    radar[np.isfinite(radar_points) & np.isfinite(radar_moved)] = 0
    radar[np.isfinite(most) & (most >= lim["radar_min_points"])] = 1
    return sees, radar


def _decide_misses(c: Classified, lim: Mapping[str, float], classes: Mapping[str, Mapping[str, float]], frame_index: np.ndarray, camera_known: bool = True,
                   unseen_known: bool = True) -> np.ndarray:
    """The order of the checks of ``why_config.CAUSES`` for the misses, written out. The first true condition wins."""
    e, n = c.extra, c.n
    if n == 0:
        return np.empty(0, dtype=object)
    dist = c.distance
    vis = e["vis"]
    far = np.isfinite(dist) & (dist > lim["camera_range_m"])
    sees, radar = inputs_seen(vis, dist, e["radar"], e["radar_moved"], lim, camera_known, unseen_known)
    hidden_reason = (camera_known and unseen_known) & (vis == "hidden_by_traffic") & ~far
    radar_none = (e["radar_ref"] == 0) & (e["radar_moved_ref"] == 0)  # every stored radar, also those the set does not have
    found_before = np.isfinite(e["ago_s"]) & (e["ago_s"] <= lim["lost_window_s"])
    # ---- 1 label doubtful
    doubt_range = _class_table(classes, c.cls, "doubt_range_m", cfg.DEFAULT_DOUBT_M)
    no_points = (e["lidar"] == 0) & radar_none & np.isfinite(dist) & (dist <= doubt_range) & (sees == 1) & (vis == "visible")
    bad_size = np.zeros(n, dtype=bool)
    for key, name, above in (("length_min", "length_m", False), ("length_max", "length_m", True), ("width_min", "width_m", False), ("width_max", "width_m", True)):
        limit = _class_table(classes, c.cls, key, np.nan)
        v = e[name]
        with np.errstate(invalid="ignore"):
            bad_size |= np.isfinite(v) & np.isfinite(limit) & ((v > limit) if above else (v < limit))
    tn, fi = e["track_n"], frame_index
    blink = np.isfinite(tn) & (tn <= lim["blink_max_frames"]) & np.isfinite(fi) & np.isfinite(e["i0"]) & (fi > e["i0"]) & (fi < e["i1"])
    doubtful = no_points | bad_size | blink
    # ---- not measurable (too little for the model to see), asked only AFTER the evidence of the model (a box near it), and only when the track was not
    #      found a moment ago
    nothing_seen = ~found_before & (sees == 0) & (radar == 0)
    # ---- 3 just appeared
    appeared = (np.isfinite(e["track_age_s"]) & (e["track_age_s"] < lim["appear_s"])) | (np.isfinite(e["since_start_s"]) & (e["since_start_s"] < lim["start_s"]))
    # ---- 6 wrong place: nearest free box of the class inside the wider distance, along or across the line of sight
    near_box = np.isfinite(e["d_near"])
    r = np.hypot(e["x_m"], e["y_m"])
    with np.errstate(invalid="ignore", divide="ignore"):
        along = (e["dx"] * e["x_m"] + e["dy"] * e["y_m"]) / r
        across = (-e["dx"] * e["y_m"] + e["dy"] * e["x_m"]) / r
    merged = near_box & (e["merged"] == 1)
    seen_now = (sees == 1) | (radar == 1)
    hidden_now = (sees == 0) & (radar == 0)
    cause = np.select(
        [doubtful, appeared, e["has_box"], e["other_class"] == 1, merged,
         near_box & np.isfinite(along) & (np.abs(along) >= np.abs(across)), near_box & np.isfinite(across),
         nothing_seen & ~hidden_reason, nothing_seen & hidden_reason,
         found_before & hidden_now, found_before & seen_now, found_before,
         (sees == 1) & (radar == 1), (sees == 1) & (radar == 0), (sees == 0) & (radar == 1)],
        ["label_doubtful", "just_appeared", "score_low", "wrong_class", "merged_with_neighbour",
         "wrong_place_along", "wrong_place_across", "outside_camera", "hidden_from_camera", "lost_hidden", "lost_in_view", "lost_unknown_view",
         "never_found_both", "never_found_camera", "never_found_radar"], default="unknown_inputs").astype(object)
    e["sees"], e["radar_has"], e["along"], e["across"] = sees, radar, along, across
    e["why_doubt"] = np.where(no_points, "points", np.where(bad_size, "size", np.where(blink, "blink", ""))).astype(object)
    e["far"] = far
    return np.asarray(cause, dtype=object)


# ----------------------------------------------------------------------------------------------------------------------- the boxes
def _boxes(run: Run, pairs: str) -> None:
    """``why_box``: every box at or above its score limit, with the label it belongs to (``owner``), its model track and its time."""
    lid, rad = box_points(run)
    bc = _cols(run, "box_v")
    run.con.execute(
        "CREATE OR REPLACE TEMP TABLE why_box AS SELECT p.prediction_key, p.recording_key, p.frame_key, b.class AS cls, b.x_m, b.y_m, b.distance_m, "
        f"{_val(bc, 'pred_track_id', 'BIGINT', 'b')} AS track, b.prediction_time_ns AS t, p.object_key AS owner, p.score, {lid} AS lidar, {rad} AS radar "
        f"FROM {pairs} p JOIN box_v b ON b.prediction_key = p.prediction_key WHERE p.prediction_key IS NOT NULL AND p.score >= p.lim")


def label_kinds(run: Run) -> list[str | None]:
    """The kinds of the labels in ``ws_pairs``, the one with most labels first; None = not known."""
    if "label_kind" not in _cols(run, "label_v"):
        return [None]
    rows = run.con.execute("SELECT l.label_kind, count(*) c FROM ws_pairs p JOIN label_v l ON l.object_key = p.object_key AND l.kind = 'object' "
                           "GROUP BY 1 ORDER BY c DESC, 1").fetchall()
    return [r[0] for r in rows] or [None]


def classify_false(run: Run, pairs: str, limits: Mapping[str, float], *, selection: bool, only: np.ndarray | None = None, label_kind: str | None = None,
                   cut: float = 0.0) -> Classified:
    """The cause of every false box at its score limit (a box that belongs to no label). ``label_kind``: only boxes of recordings with this kind of
    labels, as ``metrics`` counts them. ``cut``: boxes under it do not exist (the lowest score both runs stored)."""
    con = run.con
    _boxes(run, pairs)
    d = "sqrt((b.x_m - f.x_m)^2 + (b.y_m - f.y_m)^2)"
    kind_join = "JOIN recording rk ON rk.recording_key = w.recording_key AND rk.label_kind IS NOT DISTINCT FROM " + _q(label_kind) if label_kind is not None else ""
    con.execute(f"CREATE OR REPLACE TEMP TABLE why_f AS SELECT w.* FROM why_box w {kind_join} WHERE w.owner IS NULL")
    # labels that were found: a box close to one of them is NOT "the box of another class on a labelled object" (that object has its own box)
    con.execute(f"CREATE OR REPLACE TEMP TABLE why_hitlab AS SELECT DISTINCT object_key FROM {pairs} WHERE object_key IS NOT NULL AND prediction_key IS NOT NULL AND score >= lim")
    # labels that were missed: a box of the same class beside one of them is that object's box, in the wrong place
    con.execute(f"CREATE OR REPLACE TEMP TABLE why_misslab AS SELECT p.object_key, p.frame_key, l.class AS cls, l.x_m, l.y_m FROM {pairs} p "
                "JOIN label_v l ON l.object_key = p.object_key AND l.kind = 'object' WHERE p.object_key IS NOT NULL AND NOT (p.prediction_key IS NOT NULL AND p.score >= p.lim)")
    con.execute("CREATE OR REPLACE TEMP TABLE why_fwp AS SELECT f.prediction_key, bool_or(true) AS wrong_place FROM why_f f JOIN why_misslab m ON m.frame_key = f.frame_key "
                f"AND m.cls = f.cls WHERE sqrt((m.x_m - f.x_m)^2 + (m.y_m - f.y_m)^2) <= {limits['place_m']!r} GROUP BY 1")
    con.execute("CREATE OR REPLACE TEMP TABLE why_fdup AS SELECT f.prediction_key, bool_or(true) AS dup FROM why_f f JOIN why_box b ON b.frame_key = f.frame_key "
                "AND b.recording_key = f.recording_key AND b.prediction_key <> f.prediction_key AND b.owner IS NOT NULL AND b.cls = f.cls "
                f"WHERE {d} <= {limits['duplicate_m']!r} GROUP BY 1")
    con.execute("CREATE OR REPLACE TEMP TABLE why_fnb AS SELECT f.prediction_key, bool_or(true) AS neighbour FROM why_f f JOIN label_v l ON l.frame_key = f.frame_key "
                "AND l.kind = 'object' AND l.class <> f.cls AND l.object_key NOT IN (SELECT object_key FROM why_hitlab) "
                f"AND l.object_key IN (SELECT object_key FROM {pairs} WHERE object_key IS NOT NULL) "  # a label that counts nowhere explains nothing
                f"WHERE sqrt((l.x_m - f.x_m)^2 + (l.y_m - f.y_m)^2) <= {limits['neighbour_m']!r} GROUP BY 1")
    con.execute("CREATE OR REPLACE TEMP TABLE why_hb AS SELECT recording_key, track, t, cls, x_m, y_m FROM why_box WHERE owner IS NOT NULL AND track IS NOT NULL")
    # a model track number is not unique over a recording: the earlier right box must be of the same class (the distance is checked in numpy)
    con.execute("CREATE OR REPLACE TEMP TABLE why_fprev AS SELECT f.prediction_key, (f.t - h.t) / 1e9 AS ago_s, h.x_m AS hx, h.y_m AS hy FROM why_f f "
                "ASOF LEFT JOIN why_hb h ON f.recording_key = h.recording_key AND f.track = h.track AND f.cls = h.cls AND f.t > h.t")
    # the frames a model track has: over every box the run stored for it (at or above the cut), not only those above the score limit
    con.execute("CREATE OR REPLACE TEMP TABLE why_tn AS SELECT recording_key, pred_track_id AS track, count(*) AS n FROM box_v "
                f"WHERE pred_track_id IS NOT NULL AND score >= {float(cut)!r} GROUP BY 1, 2")
    who = "s.who" if selection else "CAST(TRUE AS BOOLEAN)"
    join_sel = "LEFT JOIN sel_b s ON s.prediction_key = f.prediction_key" if selection else ""
    t = arrow_table(con.sql(
        "SELECT f.*, fi.frame_index, fi.frame_time_ns, du.dup, nb.neighbour, wp.wrong_place, pv.ago_s, pv.hx, pv.hy, tn.n AS track_n, "
        f"{who} AS who FROM why_f f {join_sel} LEFT JOIN why_fdup du ON du.prediction_key = f.prediction_key "
        "LEFT JOIN why_fnb nb ON nb.prediction_key = f.prediction_key LEFT JOIN why_fwp wp ON wp.prediction_key = f.prediction_key LEFT JOIN why_fprev pv ON pv.prediction_key = f.prediction_key "
        "LEFT JOIN why_tn tn ON tn.recording_key = f.recording_key AND tn.track = f.track "
        "LEFT JOIN frame fi ON fi.frame_key = f.frame_key ORDER BY f.prediction_key"))
    keys = _s(t, "prediction_key")
    keep = np.ones(keys.size, dtype=bool) if only is None else np.isin(keys.astype(str), only)
    ex: dict[str, np.ndarray] = {n: _f(t, n) for n in ("ago_s", "track_n", "lidar", "radar", "track", "x_m", "y_m", "hx", "hy")}
    ex["dup"], ex["neighbour"], ex["wrong_place"] = _b(t, "dup"), _b(t, "neighbour"), _b(t, "wrong_place")
    out = Classified("false", keys, _s(t, "recording_key"), _s(t, "frame_key"), _f(t, "frame_index"), _f(t, "frame_time_ns"), _s(t, "cls"), _f(t, "distance_m"),
                     _f(t, "score"), _b(t, "who"), np.full(keys.size, label_kind, dtype=object), np.empty(keys.size, dtype=object), ex)
    out.cause = _decide_false(out, limits)
    return _take(out, keep) if not keep.all() else out


def _decide_false(c: Classified, lim: Mapping[str, float]) -> np.ndarray:
    e, n = c.extra, c.n
    if n == 0:
        return np.empty(0, dtype=object)
    outside = np.isfinite(c.distance) & (c.distance > lim["label_range_m"])
    reach = np.hypot(e["x_m"] - e["hx"], e["y_m"] - e["hy"])
    with np.errstate(invalid="ignore"):
        ghost = np.isfinite(e["ago_s"]) & (e["ago_s"] <= lim["ghost_window_s"]) & np.isfinite(reach) & (reach <= lim["ghost_speed_m_s"] * e["ago_s"] + lim["place_m"])
    pts = np.stack([e["lidar"], e["radar"]])
    known = np.isfinite(pts)
    real = (known & (pts >= lim["box_points_min"])).any(axis=0)
    empty = known.all(axis=0) & ~real
    flicker = np.isfinite(e["track_n"]) & (e["track_n"] <= 1)
    cause = np.select([e["dup"] == 1, e["neighbour"] == 1, outside, e["wrong_place"] == 1, ghost, real, flicker, empty],
                      ["duplicate", "neighbour_other_class", "outside_labelled_area", "wrong_place", "ghost", "real_unlabelled", "flicker", "nothing_there"],
                      default="unexplained").astype(object)
    e["outside"] = outside
    return np.asarray(cause, dtype=object)


# ------------------------------------------------------------------------------------------------------------------------- words
def _take(c: Classified, keep: np.ndarray) -> Classified:
    return Classified(c.kind, c.key[keep], c.recording[keep], c.frame_key[keep], c.frame_index[keep], c.frame_time_ns[keep], c.cls[keep], c.distance[keep],
                      c.score[keep], c.who[keep], c.label_kind[keep], c.cause[keep], {k: v[keep] for k, v in c.extra.items()})


def _detail(c: Classified, i: int) -> str:
    """The reason of one row in a sentence, with the numbers that decided."""
    e, why = c.extra, str(c.cause[i])
    num = lambda k: float(e[k][i])  # noqa: E731
    radar = e["radar"][i] if "radar" in e else np.nan
    if c.kind == "misses":
        if why == "label_doubtful":
            kind = e["why_doubt"][i]
            return {"points": "no lidar and no radar point in the box, and the camera sees it", "size": f"box of {num('length_m'):.1f} x {num('width_m'):.1f} m is not plausible for {c.cls[i]}",
                    "blink": "the label exists for this one frame only"}.get(kind, "")
        if why in ("outside_camera", "hidden_from_camera"):
            return f"camera: {e['vis'][i] or 'unknown'}{' (beyond its range)' if e['far'][i] else ''}; radar points {_n(radar)}"
        if why == "just_appeared":
            return f"track age {num('track_age_s'):.1f} s, {num('since_start_s'):.1f} s after the start of the recording" if np.isfinite(num("track_age_s")) else f"{num('since_start_s'):.1f} s after the start of the recording"
        if why == "score_low":
            return f"score {c.score[i]:.2f}, limit {num('lim'):.2f}"
        if why == "wrong_class":
            return "a box of another class is within the class distance"
        if why in ("merged_with_neighbour", "wrong_place_along", "wrong_place_across"):
            return f"nearest box {num('d_near'):.1f} m away: {num('along'):+.1f} m along, {num('across'):+.1f} m across the line of sight" + (", it belongs to another object" if why.startswith("merged") else "")
        if why.startswith("lost"):
            return f"the same track was found {num('ago_s'):.1f} s earlier"
        return f"camera: {e['vis'][i] or 'unknown'}; radar points {_n(radar)}"
    if why == "ghost":
        return f"the same model track (same class, within reach) was right {num('ago_s'):.1f} s earlier"
    if why == "outside_labelled_area":
        return f"{c.distance[i]:.0f} m away"
    if why == "wrong_place":
        return "a box of the same class within the wider distance of a missed object of this frame"
    return {"duplicate": "close to a box that found an object", "neighbour_other_class": "close to a label of another class", "flicker": "its model track has one stored frame",
            "nothing_there": "no lidar and no radar point inside", "real_unlabelled": "points inside, no label"}.get(why, "")


def _n(v: float) -> str:
    return "unknown" if not np.isfinite(v) else str(int(v))


def _q(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def camera_state(run: Run) -> tuple[bool, bool, str]:
    """Do the camera facts (``camera_visibility``) describe what the MODEL's cameras see? Returns (seen is known, not seen is known, note). Yes under a sensor set; for
    totals as built see :meth:`sensor_state.sets.SensorFacts.camera_view_known`. Hand-made tables are taken as they are."""
    if run.sensor is None:
        return True, True, ""
    seen, unseen, note = run.sensor.camera_view_known()
    return seen, unseen, f"run {run.run_name or run.index}: {note}" if note else ""


def limits_of(run: Run, limits: Mapping[str, float]) -> dict[str, float]:
    """The limits with the camera range of the run's sensor set, when it has one."""
    chosen = run.sensor.current.set if run.sensor is not None else None
    return dict(limits) if chosen is None or chosen.camera_range_m is None else {**limits, "camera_range_m": chosen.camera_range_m}


def causes_for(run: Run, pairs: str, limits: Mapping[str, float], classes: Mapping[str, Mapping[str, float]], *, kind: str = "misses", camera_known: bool = True,
               unseen_known: bool = True) -> dict[str, str]:
    """key -> cause for every missed label (``misses``) or every false box (``false``) of a pairs table, without a selection. The weak spot
    finder uses it to show the two largest causes of a situation."""
    c = classify_misses(run, pairs, limits, classes, selection=False, camera_known=camera_known, unseen_known=unseen_known) if kind == "misses" else classify_false(run, pairs, limits, selection=False)
    return dict(zip(c.key.tolist(), c.cause.tolist(), strict=True))

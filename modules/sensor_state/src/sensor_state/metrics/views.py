"""The three views a selection is written against: ``label_v``, ``box_v`` and ``frame_v`` (METRICS.md sections 2 and 4).

A column has the same name in all views that can know it: the box view shows every fact a box has under the name of the label
(``class``, ``x_m``, ``distance_m``, ``bearing_deg``, ``speed_m_s``, ``road_place``, ``lane_rel``, ``in_ego_path``,
``path_distance_m``, ``heading_to_path_deg`` ...); what only labels have (``lidar_points``, ``camera_visibility``, ``direction``,
``track_key`` ...) is missing there, and a part that uses it cannot select boxes. Scene facts are the same in all three.

Scene facts per recording, from data that is stored already: ``on_highway``, ``on_ramp`` (meta_json), ``in_tunnel``,
``at_intersection``, ``on_roundabout`` (the recording table): true if the recording says only yes, false if only no, otherwise
unknown (NULL). New names, because ``is_roundabout`` and others already exist as the texts yes / no / mixed. Plain columns:
``lane_count`` and ``traffic_light``. When the table ``frame_scene`` (facts per second) exists, its values replace those of the
recording for the frames it has (``road_type`` too), and its extra columns (``roundabout_in_s``, ``roundabout_ago_s``, the same
for intersection, ramp and tunnel, ``recording_left_s``, ``scene_source``, ``scene_reason`` ...) appear.

The views are built over tables that already exist on the connection (``objects``, ``frame``, ``recording``, ``prediction``,
``prediction_path``, ``run_frame``), so they can be tested on small hand-made tables. A box without path facts stays in
``box_v`` with unknown path columns (never removed).
"""

from __future__ import annotations

from typing import Any

import duckdb

from sensor_state.core.errors import UsageError
from sensor_state.metrics.selection import Views

SCENE_COLUMNS = ("on_highway", "on_ramp", "in_tunnel", "at_intersection", "on_roundabout")
PLAIN_SCENE_COLUMNS = ("lane_count", "traffic_light")
IN_AGO = tuple(f"{p}_{w}_s" for p in ("roundabout", "intersection", "ramp", "tunnel") for w in ("in", "ago"))
FRAME_SCENE_EXTRA = (*IN_AGO, "recording_left_s", "scene_source", "scene_reason", "clock_shift_s", "clock_corr")
FRAME_SCENE_REPLACES = ("road_type",)  # text of the recording that the value of the second replaces
PATH_COLUMNS = ("road_place", "lane_rel", "in_ego_path", "path_distance_m", "path_beyond_m", "path_offset_m", "path_status",
                "heading_to_path_deg")
_BOOL_JSON = {"on_highway": "is_highway", "on_ramp": "is_ramp"}
_YES_NO = {"in_tunnel": "is_tunnel", "at_intersection": "is_intersection", "on_roundabout": "is_roundabout"}


def _views(con: duckdb.DuckDBPyConnection, names: tuple[str, ...], **kw: Any) -> Views:
    """The columns of the views, and per view ``<name>_columns`` with the same columns and no row: a condition is bound to that one, because
    binding to the view itself opens every file of the store (per recording, for each condition)."""
    columns = {v: _columns(con, v) for v in names}
    for v, cols in columns.items():
        empty = ", ".join('CAST(NULL AS {}) AS "{}"'.format(t, c.replace('"', '""')) for c, t in cols.items())
        con.execute(f"CREATE OR REPLACE TEMP VIEW {v}_columns AS SELECT {empty} WHERE FALSE")
    return Views(columns=columns, **kw)


def _tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _columns(con: duckdb.DuckDBPyConnection, name: str) -> dict[str, str]:
    return {r[0]: r[1] for r in con.execute(f"DESCRIBE {name}").fetchall()}


def _list(key: str, typ: str) -> str:
    return f"TRY_CAST(CASE WHEN json_valid(meta_json) THEN json_extract(meta_json, '$.map.{key}') END AS {typ}[])"


def _tri(a: str) -> str:
    return (f"CASE WHEN {a} IS NULL OR len({a}) = 0 OR list_count({a}) < len({a}) THEN NULL "
            f"WHEN list_aggr({a}, 'bool_and') THEN TRUE WHEN NOT list_aggr({a}, 'bool_or') THEN FALSE END")


def _recording_scene(con: duckdb.DuckDBPyConnection, rec: dict[str, str]) -> None:
    sel = ["recording_key"]
    meta = "meta_json" in rec
    for out, key in _BOOL_JSON.items():
        sel.append(f"{_tri(_list(key, 'BOOLEAN')) if meta else 'CAST(NULL AS BOOLEAN)'} AS {out}")
    for out, col in _YES_NO.items():
        sel.append(f"CASE {col} WHEN 'yes' THEN TRUE WHEN 'no' THEN FALSE END AS {out}" if col in rec else f"CAST(NULL AS BOOLEAN) AS {out}")
    lanes = _list("road_lane_count", "BIGINT")
    sel.append(f"CASE WHEN {lanes} IS NULL OR len({lanes}) = 0 OR list_count({lanes}) < len({lanes}) THEN NULL "
               f"WHEN list_aggr({lanes}, 'min') = list_aggr({lanes}, 'max') THEN {lanes}[1] END AS lane_count"
               if meta else "CAST(NULL AS BIGINT) AS lane_count")
    sel.append(f"{_tri(_list('has_traffic_signal', 'BOOLEAN'))} AS traffic_light" if meta else "CAST(NULL AS BOOLEAN) AS traffic_light")
    con.execute(f"CREATE OR REPLACE VIEW recording_scene AS SELECT {', '.join(sel)} FROM recording")


def _replaced(fs_cols: dict[str, str] | None, cols: dict[str, str], alias: str) -> str:
    """``alias.* EXCLUDE (...)``: the recording columns that the value of the second replaces (``road_type``)."""
    drop = [c for c in FRAME_SCENE_REPLACES if fs_cols is not None and c in fs_cols and c in cols]
    return f"{alias}.* EXCLUDE ({', '.join(drop)})" if drop else f"{alias}.*"


def _recording_part(fs_cols: dict[str, str] | None, rec: dict[str, str]) -> str:
    drop = ["recording_key", *(c for c in FRAME_SCENE_REPLACES if fs_cols is not None and c in fs_cols and c in rec)]
    return f"r.* EXCLUDE ({', '.join(drop)})"


def _scene_select(fs_cols: dict[str, str] | None, rec_alias: str, rec_cols: dict[str, str]) -> str:
    """Select-list pieces for the scene columns; ``s`` = recording_scene, ``fs`` = frame_scene (or None), ``rec_alias`` = the table
    that has the text columns of the recording."""
    parts = []
    for c in FRAME_SCENE_REPLACES:
        if fs_cols is not None and c in fs_cols:
            parts.append(f"CASE WHEN fs.frame_key IS NOT NULL THEN fs.{c} ELSE {rec_alias + '.' + c if c in rec_cols else 'NULL'} END AS {c}")
    for c in SCENE_COLUMNS:
        if fs_cols is not None and c in fs_cols:
            parts.append(f"CASE WHEN fs.frame_key IS NOT NULL THEN fs.{c} ELSE s.{c} END AS {c}")
        else:
            parts.append(f"s.{c} AS {c}")
    parts += [f"s.{c} AS {c}" for c in PLAIN_SCENE_COLUMNS]
    if fs_cols is not None:
        parts += [f"fs.{c} AS {c}" for c in FRAME_SCENE_EXTRA if c in fs_cols]
    return ", ".join(parts)


def _fact_views(con: duckdb.DuckDBPyConnection, have: set[str]) -> tuple[dict[str, str] | None, dict[str, str], Any]:
    """``recording_scene``, ``label_v`` and ``frame_v``: they need the dataset tables only (no run)."""
    need = {"objects", "frame", "recording"} - have
    if need:
        raise UsageError(f"the store has no {', '.join(sorted(need))}: build a dataset version first")
    rec = _columns(con, "recording")
    _recording_scene(con, rec)
    fs_cols = _columns(con, "frame_scene") if "frame_scene" in have else None
    obj_cols = _columns(con, "objects")
    scene_o, scene_r = _scene_select(fs_cols, "o", obj_cols), _scene_select(fs_cols, "r", rec)
    fs_join = lambda key: f"LEFT JOIN frame_scene fs ON fs.frame_key = {key}" if fs_cols is not None else ""  # noqa: E731
    con.execute(f"CREATE OR REPLACE VIEW label_v AS SELECT {_replaced(fs_cols, obj_cols, 'o')}, {scene_o} FROM objects o "
                f"LEFT JOIN recording_scene s ON s.recording_key = o.recording_key {fs_join('o.frame_key')}")
    con.execute(f"CREATE OR REPLACE VIEW frame_v AS SELECT f.*, {_recording_part(fs_cols, rec)}, {scene_r} FROM frame f "
                f"LEFT JOIN recording r ON r.recording_key = f.recording_key "
                f"LEFT JOIN recording_scene s ON s.recording_key = f.recording_key {fs_join('f.frame_key')}")
    return fs_cols, rec, fs_join


def create_fact_views(con: duckdb.DuckDBPyConnection) -> Views:
    """The views of a store WITHOUT a run: ``recording_scene``, ``label_v`` and ``frame_v`` (a complete SELECT on facts needs no more)."""
    fs_cols, _, _ = _fact_views(con, _tables(con))
    return _views(con, ("label_v", "frame_v"), scene=(*SCENE_COLUMNS, *PLAIN_SCENE_COLUMNS,
                 *(c for c in FRAME_SCENE_EXTRA if fs_cols and c in fs_cols)), path_columns=PATH_COLUMNS, has_frame_scene=fs_cols is not None)


def create_views(con: duckdb.DuckDBPyConnection) -> Views:
    """Create ``recording_scene``, ``label_v``, ``box_v`` and ``frame_v`` on ``con`` and describe them."""
    have = _tables(con)
    need = {"prediction", "run_frame"} - have
    if need:
        raise UsageError(f"the store has no {', '.join(sorted(need))}: build a dataset version, add a run and match it first")
    fs_cols, rec, fs_join = _fact_views(con, have)
    scene_r = _scene_select(fs_cols, "r", rec)
    notes: list[str] = []
    pp = _columns(con, "prediction_path") if "prediction_path" in have else {}
    if "prediction_path" not in have:
        notes.append("this match set has no path facts of boxes: lane and path conditions are unknown for every box")
    elif "pred_heading_to_path_deg" not in pp:
        notes.append("this match set has no pred_heading_to_path_deg: the heading of boxes to the path is unknown "
                     "(match again with a newer version to get it)")

    def ppc(name: str, typ: str) -> str:
        return f"pp.{name}" if name in pp else f"CAST(NULL AS {typ})"

    box = ", ".join([
        "p.prediction_key", "p.recording_key", "rf.frame_key", "p.prediction_time_ns", "p.pred_index", "p.score",
        "p.pred_class AS class", "p.pred_source_class AS source_class", "p.pred_x_m AS x_m", "p.pred_y_m AS y_m", "p.pred_z_m AS z_m",
        "p.pred_length_m AS length_m", "p.pred_width_m AS width_m", "p.pred_height_m AS height_m", "p.pred_yaw_deg AS yaw_deg",
        "p.pred_distance_m AS distance_m", "degrees(atan2(p.pred_y_m, p.pred_x_m)) AS bearing_deg",
        "p.pred_vx_m_s AS vx_m_s", "p.pred_vy_m_s AS vy_m_s", "sqrt(p.pred_vx_m_s * p.pred_vx_m_s + p.pred_vy_m_s * p.pred_vy_m_s) AS speed_m_s",
        "p.pred_track_id",
        f"{ppc('pred_path_status', 'VARCHAR')} AS path_status", f"{ppc('pred_path_offset_m', 'DOUBLE')} AS path_offset_m",
        f"{ppc('pred_path_distance_m', 'DOUBLE')} AS path_distance_m", f"{ppc('pred_path_beyond_m', 'DOUBLE')} AS path_beyond_m",
        f"{ppc('pred_road_place', 'VARCHAR')} AS road_place", f"{ppc('pred_lane_rel', 'BIGINT')} AS lane_rel",
        f"{ppc('pred_in_ego_path', 'BOOLEAN')} AS in_ego_path",
        f"{ppc('pred_heading_to_path_deg', 'DOUBLE')} AS heading_to_path_deg",
        "f.* EXCLUDE (frame_key, recording_key)", _recording_part(fs_cols, rec), scene_r])
    pp_join = "LEFT JOIN prediction_path pp ON pp.prediction_key = p.prediction_key" if "prediction_path" in have else ""
    con.execute(f"CREATE OR REPLACE VIEW box_v AS SELECT {box} FROM prediction p {pp_join} "
                "LEFT JOIN run_frame rf ON rf.recording_key = p.recording_key AND rf.prediction_time_ns = p.prediction_time_ns "
                "AND rf.link_status = 'ok' LEFT JOIN frame f ON f.frame_key = rf.frame_key "
                "LEFT JOIN recording r ON r.recording_key = p.recording_key "
                f"LEFT JOIN recording_scene s ON s.recording_key = p.recording_key {fs_join('rf.frame_key')}")
    return _views(con, ("label_v", "box_v", "frame_v"), scene=(*SCENE_COLUMNS, *PLAIN_SCENE_COLUMNS,
                 *(c for c in FRAME_SCENE_EXTRA if fs_cols and c in fs_cols)), path_columns=PATH_COLUMNS, has_frame_scene=fs_cols is not None,
                 notes=notes)

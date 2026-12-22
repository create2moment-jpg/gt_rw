"""Fixtures of the metrics tests: hand-made tables (every number worked out by hand), a hand-made ``Rows`` and a small real store.

``hand_run`` builds the tables a match set has (``objects``, ``frame``, ``recording``, ``prediction``, ``prediction_path``,
``run_frame``, ``match``) on an in-memory DuckDB connection from a list of cases, so a test can say exactly which label has
which box with which score and lane, and what the right answer is."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from sensor_state.metrics import numbers as nb
from sensor_state.metrics.rows import Run, make_run

NS = 1_000_000_000
S, F, I, B = pa.string(), pa.float64(), pa.int64(), pa.bool_()  # noqa: E741
RULE_DEFS = {"near05m": 0.5, "near1m": 1.0, "strict": 2.0, "far4m": 4.0}


def _table(con: duckdb.DuckDBPyConnection, name: str, schema: Mapping[str, pa.DataType], rows: Sequence[Mapping[str, Any]]) -> None:
    t = pa.Table.from_pylist([dict(r) for r in rows], schema=pa.schema(list(schema.items())))
    con.register(f"_{name}", t)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _{name}")
    con.unregister(f"_{name}")


def _meta(flags: Mapping[str, Any] | None) -> str | None:
    return None if flags is None else json.dumps({"map": dict(flags)})


def _result(c: Mapping[str, Any], lab: Mapping[str, Any] | None, score: float, by_class: Mapping[str, float] | None, release_score: float) -> str:
    """The ``result`` of a pair: hit at or above the limit of the class of the label, else below_score."""
    if c["result"]:
        return str(c["result"])
    limit = (by_class or {}).get((lab or {}).get("class", "PassengerCar"), release_score)
    return "hit" if score >= limit else "below_score"


def case(rec: str = "r1", frame: int = 1, *, label: Mapping[str, Any] | None = None, box: Mapping[str, Any] | None = None, pair: bool = True,
         pair_in: Sequence[str] | None = None, result: str | None = None, errors: Mapping[str, float] | None = None, kind: str = "object") -> dict[str, Any]:
    """One label, or one box, or a pair. ``label``/``box`` keys: class, distance, x, y, road_place, lane_rel, in_ego_path,
    path_distance, heading, lidar_points, score (box), no_path (box without path facts). ``pair_in``: the rules that pair them
    (default: all); in the others the label is a miss and the box a false box. ``result``: 'not_supported' or 'ignored'."""
    return {"rec": rec, "frame": frame, "label": label, "box": box, "pair": pair, "pair_in": pair_in, "result": result,
            "errors": dict(errors or {}), "kind": kind}


def hand_run(cases: Sequence[dict[str, Any]], *, rules: Sequence[str] = ("strict",), score_min: float = 0.05, path_score_min: float | None = None,
             run_name: str = "A", index: int = 0, recordings: Mapping[str, Mapping[str, Any]] | None = None, evaluated: Sequence[tuple[str, int]] | None = None,
             release_score: float = 0.3, by_class: Mapping[str, float] | None = None, heading: bool = True, problems: Sequence[Mapping[str, str]] = (),
             frame_scene: Sequence[Mapping[str, Any]] | None = None, run_extra: Mapping[str, Any] | None = None, n_extra_recordings: int = 0) -> Run:
    """A :class:`Run` on hand-made tables. ``recordings``: per recording key {kind, meta (map flags), time_of_day, precipitation, is_tunnel,
    is_intersection, is_roundabout}. ``evaluated``: (rec, frame) pairs the run evaluated (default: every frame of the cases)."""
    recordings = {**{c["rec"]: {} for c in cases}, **(recordings or {})}
    con = duckdb.connect()
    frames = sorted({(c["rec"], c["frame"]) for c in cases})
    evaluated_set = set(frames) if evaluated is None else set(evaluated)
    rec_rows, frame_rows, obj_rows, pred_rows, path_rows, rf_rows, match_rows = [], [], [], [], [], [], []
    for k, info in recordings.items():
        rec_rows.append({"recording_key": k, "start_ns": 0, "duration_s": 10.0, "n_frames": 10, "label_kind": info.get("kind", "manual"),
                         "time_of_day": info.get("time_of_day"), "precipitation": info.get("precipitation"), "is_tunnel": info.get("is_tunnel"),
                         "is_intersection": info.get("is_intersection"), "is_roundabout": info.get("is_roundabout"), "meta_json": _meta(info.get("meta"))})
    for n in range(n_extra_recordings):
        rec_rows.append({"recording_key": f"extra{n}", "start_ns": 0, "duration_s": 1.0, "n_frames": 1, "label_kind": "manual", "time_of_day": None,
                         "precipitation": None, "is_tunnel": None, "is_intersection": None, "is_roundabout": None, "meta_json": None})
    rule_ids = list(rules)
    for rec, fi in frames:
        key = f"{rec}-f{fi}"
        frame_rows.append({"frame_key": key, "recording_key": rec, "frame_clock": "tai", "frame_index": fi, "frame_time_ns": NS * fi, "labelled": True,
                           "gap_s": 0.5, "ego_speed_m_s": 10.0})
        if (rec, fi) in evaluated_set:
            rf_rows.append({"recording_key": rec, "prediction_time_ns": NS * fi, "frame_key": key, "link_offset_ms": 0.0, "link_status": "ok",
                            "n_predictions": 0})
    counter: dict[tuple[str, int], int] = {}
    for c in cases:
        rec, fi = c["rec"], c["frame"]
        key = f"{rec}-f{fi}"
        i = counter[(rec, fi)] = counter.get((rec, fi), 0) + 1
        info = recordings[rec]
        ok, pk = (f"{key}-o{i}" if c["label"] is not None else None), (f"{key}-p{i}" if c["box"] is not None else None)
        lab, bx = c["label"], c["box"]
        if lab is not None:
            x = lab.get("x", lab.get("distance", 10.0))
            obj_rows.append({"object_key": ok, "frame_key": key, "recording_key": rec, "track_key": lab.get("track", ok), "kind": c["kind"],
                             "class": lab.get("class", "PassengerCar"), "x_m": float(x), "y_m": float(lab.get("y", 0.0)),
                             "distance_m": lab.get("distance", float(x)), "bearing_deg": 0.0, "road_place": lab.get("road_place"),
                             "lane_rel": lab.get("lane_rel"), "in_ego_path": lab.get("in_ego_path"), "path_distance_m": lab.get("path_distance"),
                             "path_beyond_m": 0.0, "path_status": "ok", "length_m": 4.0, "ego_speed_m_s": 10.0,
                             "heading_to_path_deg": lab.get("heading"), "speed_m_s": 5.0, "lidar_points": lab.get("lidar_points"),
                             "camera_visibility": lab.get("camera_visibility"), "direction": lab.get("direction"), "frame_index": fi,
                             "frame_time_ns": NS * fi, "label_kind": info.get("kind", "manual"), "time_of_day": info.get("time_of_day"),
                             "precipitation": info.get("precipitation"), "is_tunnel": info.get("is_tunnel"),
                             "is_intersection": info.get("is_intersection"), "is_roundabout": info.get("is_roundabout"),
                             "meta_json": _meta(info.get("meta"))})
        if bx is not None:
            x = bx.get("x", bx.get("distance", 10.0))
            pred_rows.append({"prediction_key": pk, "recording_key": rec, "prediction_time_ns": NS * fi, "pred_index": i, "score": float(bx["score"]),
                              "pred_class": bx.get("class", "PassengerCar"), "pred_source_class": "x", "pred_x_m": float(x), "pred_y_m": float(bx.get("y", 0.0)),
                              "pred_z_m": 0.0, "pred_length_m": 4.0, "pred_width_m": 2.0, "pred_height_m": 1.5, "pred_yaw_deg": 0.0, "pred_vx_m_s": 1.0,
                              "pred_vy_m_s": 0.0, "pred_track_id": i, "pred_distance_m": bx.get("distance", float(x))})
            nopath = bx.get("no_path", False)
            path_rows.append({"prediction_key": pk, "pred_path_status": "not_computed" if nopath else "ok", "pred_path_offset_m": None,
                              "pred_path_distance_m": None if nopath else bx.get("path_distance"), "pred_path_beyond_m": None if nopath else 0.0,
                              "pred_road_place": None if nopath else bx.get("road_place"), "pred_lane_rel": None if nopath else bx.get("lane_rel"),
                              "pred_in_ego_path": None if nopath else bx.get("in_ego_path"), "pred_heading_to_path_deg": None if nopath else bx.get("heading")})
        if (rec, fi) not in evaluated_set:
            continue
        for rid in rule_ids:
            paired = c["pair"] and lab is not None and bx is not None and (c["pair_in"] is None or rid in c["pair_in"])
            e = c["errors"]
            err = {"x_error_m": e.get("x", 0.3), "y_error_m": e.get("y", 0.4), "speed_error_m_s": 0.0, "vx_error_m_s": e.get("vx", 0.3), "vy_error_m_s": e.get("vy", 0.4),
                   "yaw_error_deg": e.get("yaw", 2.0), "length_error_m": 0.0}
            none = {k: None for k in err}
            base = {"rule_id": rid, "recording_key": rec, "frame_key": key}

            if paired and lab is not None and bx is not None:
                match_rows.append({**base, "object_key": ok, "prediction_key": pk, "result": _result(c, lab, bx["score"], by_class, release_score), "score": float(bx["score"]),
                                   "match_distance_m": 0.5, **err})
            else:
                if lab is not None:
                    match_rows.append({**base, "object_key": ok, "prediction_key": None, "result": c["result"] or "miss", "score": None,
                                       "match_distance_m": None, **none})
                if bx is not None:
                    match_rows.append({**base, "object_key": None, "prediction_key": pk, "score": float(bx["score"]), "match_distance_m": None,
                                       "result": c["result"] or ("false" if bx["score"] >= release_score else "below_score"), **none})
    _table(con, "recording", {"recording_key": S, "start_ns": I, "duration_s": F, "n_frames": I, "label_kind": S, "time_of_day": S, "precipitation": S,
                              "is_tunnel": S, "is_intersection": S, "is_roundabout": S, "meta_json": S}, rec_rows)
    _table(con, "frame", {"frame_key": S, "recording_key": S, "frame_clock": S, "frame_index": I, "frame_time_ns": I, "labelled": B, "gap_s": F,
                          "ego_speed_m_s": F}, frame_rows)
    _table(con, "objects", {"object_key": S, "frame_key": S, "recording_key": S, "track_key": S, "kind": S, "class": S, "x_m": F, "y_m": F, "distance_m": F,
                            "bearing_deg": F, "road_place": S, "lane_rel": I, "in_ego_path": B, "path_distance_m": F, "path_beyond_m": F,
                            "path_status": S, "length_m": F, "ego_speed_m_s": F, "heading_to_path_deg": F, "speed_m_s": F, "lidar_points": I, "camera_visibility": S, "direction": S, "frame_index": I,
                            "frame_time_ns": I, "label_kind": S, "time_of_day": S, "precipitation": S, "is_tunnel": S, "is_intersection": S,
                            "is_roundabout": S, "meta_json": S}, obj_rows)
    _table(con, "prediction", {"prediction_key": S, "recording_key": S, "prediction_time_ns": I, "pred_index": I, "score": F, "pred_class": S,
                               "pred_source_class": S, "pred_x_m": F, "pred_y_m": F, "pred_z_m": F, "pred_length_m": F, "pred_width_m": F,
                               "pred_height_m": F, "pred_yaw_deg": F, "pred_vx_m_s": F, "pred_vy_m_s": F, "pred_track_id": I, "pred_distance_m": F},
           pred_rows)
    pp_schema = {"prediction_key": S, "pred_path_status": S, "pred_path_offset_m": F, "pred_path_distance_m": F, "pred_path_beyond_m": F,
                 "pred_road_place": S, "pred_lane_rel": I, "pred_in_ego_path": B, "pred_heading_to_path_deg": F}
    if not heading:
        pp_schema.pop("pred_heading_to_path_deg")
        path_rows = [{k: v for k, v in r.items() if k != "pred_heading_to_path_deg"} for r in path_rows]
    _table(con, "prediction_path", pp_schema, path_rows)
    _table(con, "run_frame", {"recording_key": S, "prediction_time_ns": I, "frame_key": S, "link_offset_ms": F, "link_status": S, "n_predictions": I}, rf_rows)
    _table(con, "match", {"rule_id": S, "recording_key": S, "frame_key": S, "object_key": S, "prediction_key": S, "result": S, "score": F, "match_distance_m": F,
                          "x_error_m": F, "y_error_m": F, "speed_error_m_s": F, "vx_error_m_s": F, "vy_error_m_s": F, "yaw_error_deg": F,
                          "length_error_m": F}, match_rows)
    if frame_scene is not None:
        scene_f = ("roundabout_in_s", "roundabout_ago_s", "intersection_in_s", "intersection_ago_s", "ramp_in_s", "ramp_ago_s", "tunnel_in_s",
                   "tunnel_ago_s", "recording_left_s", "clock_shift_s", "clock_corr")
        scene_b = ("on_highway", "on_ramp", "in_tunnel", "at_intersection", "on_roundabout")
        _table(con, "frame_scene", {"frame_key": S, **dict.fromkeys(scene_b, B), **dict.fromkeys(scene_f, F), "road_type": S, "scene_source": S,
                                    "scene_reason": S},
               [{**dict.fromkeys(("frame_key", *scene_b, *scene_f, "road_type", "scene_source", "scene_reason")), "scene_reason": "ok", **r}
                for r in frame_scene])
    manifest_rules = {r: {"id": r, "distance_m": RULE_DEFS.get(r, 2.0), "same_class": r != "any_class", "score_min": release_score,
                          "by_class": dict(by_class or {}), "strategy": "greedy_center_bev"} for r in rule_ids}
    match = {"rules": manifest_rules, "run_id": f"run-{run_name}", "dataset_version": "ds", "problems": [],
             "path": {"score_min": score_min if path_score_min is None else path_score_min}}
    run = {"limits": {"score_min": score_min}, "run_name": run_name, "problems": list(problems), **(run_extra or {})}
    return make_run(con, index=index, store="hand", match_set_id=f"ms-{run_name}", run_id=f"run-{run_name}", run_name=run_name, dataset_version="ds",
                    match=match, run=run, lock_folder=None)


def make_rows(specs: Sequence[Mapping[str, Any]], limit: float = 0.3) -> nb.Rows:
    """A ``Rows`` from short dictionaries: label (bool), box (score or None), l_in, b_in (1/0/-1; default 1), cls, dist, rec, key, pos, yaw, vel,
    near_class, near_pos, group."""
    n = len(specs)
    get = lambda k, d: [s.get(k, d) for s in specs]  # noqa: E731
    is_label = np.array([s.get("label", True) for s in specs], dtype=bool)
    score = np.array([np.nan if s.get("box") is None else float(s["box"]) for s in specs])
    is_box = np.isfinite(score)
    return nb.Rows(
        recording=np.array(get("rec", 0), dtype=np.int64), frame_key=np.array([f"f{s.get('frame', i)}" for i, s in enumerate(specs)], dtype=object),
        object_key=np.array([f"o{i}" if s.get("label", True) else "" for i, s in enumerate(specs)], dtype=object),
        prediction_key=np.array([s.get("pkey", f"p{i:04d}") if np.isfinite(sc) else "" for i, (s, sc) in enumerate(zip(specs, score, strict=True))], dtype=object),
        is_label=is_label, is_box=is_box, score=score,
        label_in=np.array([s.get("l_in", 1) if s.get("label", True) else 0 for s in specs], dtype=np.int8),
        box_in=np.array([s.get("b_in", 1) if np.isfinite(sc) else 0 for s, sc in zip(specs, score, strict=True)], dtype=np.int8),
        cls=np.array(get("cls", "A"), dtype=object), distance=np.array(get("dist", 10.0), dtype=float), group=np.array(get("group", ""), dtype=object),
        label_kind=np.array(get("kind", None), dtype=object), label_lane=np.array(get("l_lane", None), dtype=object),
        box_lane=np.array(get("b_lane", None), dtype=object), pos_err=np.array(get("pos", np.nan), dtype=float),
        yaw_err=np.array(get("yaw", np.nan), dtype=float), vel_err=np.array(get("vel", np.nan), dtype=float), limit=np.full(n, limit),
        near_class=np.array(get("near_class", False), dtype=bool), near_pos=np.array(get("near_pos", False), dtype=bool))


RULES_TOML = """
[rule.strict]
distance_m = 2.0
same_class = true
score_min = 0.3
[rule.near05m]
distance_m = 0.5
same_class = true
score_min = 0.3
[rule.near1m]
distance_m = 1.0
same_class = true
score_min = 0.3
[rule.far4m]
distance_m = 4.0
same_class = true
score_min = 0.3
[rule.any_class]
distance_m = 2.0
same_class = false
score_min = 0.3
"""


def real_store(tmp_path: Path, *, recs: int = 3, frames: int = 8, runs: Sequence[Sequence[str]] = (("seed=1",),), names: Sequence[str] = ("A",)) -> dict[str, Any]:
    """A small real store: a dataset version of synthetic scenes (ego drives 10 m/s, three cars ahead), one synthetic run per entry of
    ``runs`` (reader options) matched with rules of 0.5, 1, 2 and 4 m. Returns {store, run_ids, match_set_ids}."""
    from helpers import reader_of

    import sensor_state
    from sensor_state import app
    from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points

    def scene(i: int) -> SceneRecording:
        out = []
        for f in range(frames):
            labels = [box(1, (15.0, 0.0, 0.75)), box(2, (30.0, 0.0, 0.75)), box(3, (20.0, 3.5, 0.75)), box(4, (60.0, -3.5, 0.75))]
            out.append(SceneFrame(NS + f * NS // 2, labels, ego_at(5.0 * f, 0.0, 0.0, 10.0), radar_points([]), lidar_points([])))
        return SceneRecording(key=f"{i + 1:064x}", frames=out)

    store = str(tmp_path / "store")
    assert sensor_state.build(out=store, reader=reader_of(*[scene(i) for i in range(recs)])).exit_code == 0
    rules = tmp_path / "rules.toml"
    rules.write_text(RULES_TOML, encoding="utf-8")
    ids, sets = [], []
    for opts, name in zip(runs, names, strict=True):
        r = app.add_run(store=store, reader="synthetic", data=store, reader_options=list(opts), run_name=name)
        assert r.exit_code == 0, r.problems
        ids.append(r.result["run_id"])
        m = app.match(store=store, run=r.result["run_id"], rules_file=str(rules))
        assert m.exit_code == 0, m.problems
        sets.append(m.result["match_set_id"])
    return {"store": store, "run_ids": ids, "match_set_ids": sets}


def approx_equal(a: Any, b: Any, tol: float = 1e-9) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and math.isclose(a, b, abs_tol=tol))

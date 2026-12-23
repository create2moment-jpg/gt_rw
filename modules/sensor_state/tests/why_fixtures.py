"""Hand-made scenes for the tests of ``why``: one label or box per line, every number worked out by hand.

``why_run`` builds the tables of a match set on an in-memory DuckDB connection (like ``metrics_fixtures.hand_run``) with the extra facts
the causes need: size, camera view, radar and lidar points, age of the track, and the model's track id of a box. A label is a
dictionary (``label(...)``); a label that was found has ``box=`` (its box, score and place); a label without ``box`` is missed. The
builder adds a second label of the same track one frame later (found, at the same place), so that no label looks like a single-frame
label, unless ``solo=True``. A box without a label is a false box (``fbox(...)``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import duckdb
from metrics_fixtures import NS, B, F, I, S, _table

from sensor_state.metrics.rows import Run, make_run

FRAMES = 40  # frames per recording, at 2 per second (so frame 20 is 10 s from the start and from the end)


def label(name: str, *, rec: str = "r1", frame: int = 20, cls: str = "PassengerCar", x: float = 30.0, y: float = 0.0, length: float | None = None,
          width: float | None = None, vis: str | None = "visible", radar: int | None = 8, radar_moved: int | None = 8, lidar: int | None = 100,
          age: float | None = 30.0, track: str | None = None, box: Mapping[str, Any] | None = None, solo: bool = False) -> dict[str, Any]:
    """A label. ``box``: {score, x, y, cls, track} of the box that was paired with it (default place: the label's)."""
    size = {"PassengerCar": (4.5, 1.9), "Pedestrian": (0.7, 0.7), "LargeVehicle": (10.0, 2.5)}.get(cls, (4.0, 2.0))
    return {"name": name, "rec": rec, "frame": frame, "cls": cls, "x": x, "y": y, "length": size[0] if length is None else length,
            "width": size[1] if width is None else width, "vis": vis, "radar": radar, "radar_moved": radar_moved, "lidar": lidar, "age": age,
            "track": track or f"T-{name}", "box": box, "solo": solo}


def fbox(name: str, *, rec: str = "r1", frame: int = 20, cls: str = "PassengerCar", x: float = 30.0, y: float = 0.0, score: float = 0.8,
         track: int | None = None) -> dict[str, Any]:
    """A box without a label."""
    return {"name": name, "rec": rec, "frame": frame, "cls": cls, "x": x, "y": y, "score": score, "track": track}


def why_run(labels: Sequence[dict[str, Any]], boxes: Sequence[dict[str, Any]] = (), *, recs: Sequence[str] = ("r1",), name: str = "A", index: int = 0,
            release_score: float = 0.3, score_min: float = 0.05, kinds: Mapping[str, str | None] | None = None) -> Run:
    """A :class:`Run`. Keys: label ``{rec}-f{frame}-{name}``, box of a label ``...-pb``, false box ``{rec}-f{frame}-{name}``."""
    con = duckdb.connect()
    kinds = dict(kinds or {})
    rec_rows = [{"recording_key": r, "start_ns": 0, "duration_s": FRAMES / 2, "n_frames": FRAMES, "label_kind": kinds.get(r, "manual"), "time_of_day": "Day",
                 "precipitation": "None", "is_tunnel": "no", "is_intersection": "no", "is_roundabout": "no", "meta_json": json.dumps({"map": {}}),
                 "road_type": "urban"} for r in recs]
    frame_rows, rf_rows = [], []
    for r in recs:
        for f in range(FRAMES):
            fk = f"{r}-f{f}"
            frame_rows.append({"frame_key": fk, "recording_key": r, "frame_clock": "tai", "frame_index": f, "frame_time_ns": NS * f // 2, "labelled": True, "gap_s": 0.5,
                               "ego_speed_m_s": 10.0, "ego_yaw_rate_deg_s": 0.5})
            rf_rows.append({"recording_key": r, "prediction_time_ns": NS * f // 2, "frame_key": fk, "link_offset_ms": 0.0, "link_status": "ok", "n_predictions": 0})
    obj_rows, pred_rows, match_rows = [], [], []
    base = {"rule_id": "strict"}
    none = {"match_distance_m": None, "x_error_m": None, "y_error_m": None, "speed_error_m_s": None, "vx_error_m_s": None, "vy_error_m_s": None, "yaw_error_deg": None,
            "length_error_m": None}

    def add_box(key: str, rec: str, frame: int, cls: str, x: float, y: float, score: float, track: int | None) -> None:
        pred_rows.append({"prediction_key": key, "recording_key": rec, "prediction_time_ns": NS * frame // 2, "pred_index": len(pred_rows), "score": score, "pred_class": cls,
                          "pred_source_class": "x", "pred_x_m": x, "pred_y_m": y, "pred_z_m": 0.0, "pred_length_m": 4.0, "pred_width_m": 2.0, "pred_height_m": 1.5,
                          "pred_yaw_deg": 0.0, "pred_vx_m_s": 0.0, "pred_vy_m_s": 0.0, "pred_track_id": track, "pred_distance_m": (x * x + y * y) ** 0.5})

    def add_label(spec: Mapping[str, Any], frame: int, key: str, box: Mapping[str, Any] | None, age: float | None) -> None:
        r = spec["rec"]
        fk = f"{r}-f{frame}"
        obj_rows.append({"object_key": key, "frame_key": fk, "recording_key": r, "track_key": spec["track"], "kind": "object", "class": spec["cls"], "x_m": spec["x"],
                         "y_m": spec["y"], "distance_m": (spec["x"] ** 2 + spec["y"] ** 2) ** 0.5, "length_m": spec["length"], "width_m": spec["width"],
                         "camera_visibility": spec["vis"], "radar_points": spec["radar"], "radar_points_moved": spec["radar_moved"], "lidar_points": spec["lidar"],
                         "track_age_s": age, "frame_index": frame, "frame_time_ns": NS * frame // 2, "label_kind": kinds.get(r, "manual"), "time_of_day": "Day",
                         "precipitation": "None", "road_type": "urban", "meta_json": json.dumps({"map": {}}), "is_tunnel": "no", "is_intersection": "no",
                         "is_roundabout": "no"})
        if box is None:
            match_rows.append({**base, "recording_key": r, "frame_key": fk, "object_key": key, "prediction_key": None, "result": "miss", "score": None, **none})
            return
        pk = f"{key}-pb"
        bx, by = box.get("x", spec["x"]), box.get("y", spec["y"])
        add_box(pk, r, frame, box.get("cls", spec["cls"]), bx, by, float(box["score"]), box.get("track"))
        match_rows.append({**base, "recording_key": r, "frame_key": fk, "object_key": key, "prediction_key": pk, "score": float(box["score"]),
                           "result": "hit" if box["score"] >= release_score else "below_score", **{**none, "match_distance_m": 0.5, "x_error_m": 0.2, "y_error_m": 0.2}})

    for s in labels:
        add_label(s, s["frame"], f"{s['rec']}-f{s['frame']}-{s['name']}", s["box"], s["age"])
        if not s["solo"] and s["frame"] + 1 < FRAMES:
            add_label(s, s["frame"] + 1, f"{s['rec']}-f{s['frame'] + 1}-{s['name']}-next", {"score": 0.9, "track": 5000 + len(obj_rows)}, (s["age"] or 0.0) + 0.5)
    for b in boxes:
        key = f"{b['rec']}-f{b['frame']}-{b['name']}"
        add_box(key, b["rec"], b["frame"], b["cls"], b["x"], b["y"], b["score"], b["track"])
        match_rows.append({**base, "recording_key": b["rec"], "frame_key": f"{b['rec']}-f{b['frame']}", "object_key": None, "prediction_key": key, "score": b["score"],
                           "result": "false" if b["score"] >= release_score else "below_score", **none})
    _table(con, "recording", {"recording_key": S, "start_ns": I, "duration_s": F, "n_frames": I, "label_kind": S, "time_of_day": S, "precipitation": S, "is_tunnel": S,
                              "is_intersection": S, "is_roundabout": S, "meta_json": S, "road_type": S}, rec_rows)
    _table(con, "frame", {"frame_key": S, "recording_key": S, "frame_clock": S, "frame_index": I, "frame_time_ns": I, "labelled": B, "gap_s": F, "ego_speed_m_s": F,
                          "ego_yaw_rate_deg_s": F}, frame_rows)
    _table(con, "objects", {"object_key": S, "frame_key": S, "recording_key": S, "track_key": S, "kind": S, "class": S, "x_m": F, "y_m": F, "distance_m": F, "length_m": F,
                            "width_m": F, "camera_visibility": S, "radar_points": I, "radar_points_moved": I, "lidar_points": I, "track_age_s": F, "frame_index": I,
                            "frame_time_ns": I, "label_kind": S, "time_of_day": S, "precipitation": S, "road_type": S, "meta_json": S, "is_tunnel": S,
                            "is_intersection": S, "is_roundabout": S}, obj_rows)
    _table(con, "prediction", {"prediction_key": S, "recording_key": S, "prediction_time_ns": I, "pred_index": I, "score": F, "pred_class": S, "pred_source_class": S, "pred_x_m": F,
                               "pred_y_m": F, "pred_z_m": F, "pred_length_m": F, "pred_width_m": F, "pred_height_m": F, "pred_yaw_deg": F, "pred_vx_m_s": F, "pred_vy_m_s": F,
                               "pred_track_id": I, "pred_distance_m": F}, pred_rows)
    _table(con, "run_frame", {"recording_key": S, "prediction_time_ns": I, "frame_key": S, "link_offset_ms": F, "link_status": S, "n_predictions": I}, rf_rows)
    _table(con, "match", {"rule_id": S, "recording_key": S, "frame_key": S, "object_key": S, "prediction_key": S, "result": S, "score": F, "match_distance_m": F, "x_error_m": F,
                          "y_error_m": F, "speed_error_m_s": F, "vx_error_m_s": F, "vy_error_m_s": F, "yaw_error_deg": F, "length_error_m": F}, match_rows)
    rules = {"strict": {"id": "strict", "distance_m": 2.0, "same_class": True, "score_min": release_score, "by_class": {}, "strategy": "greedy_center_bev"}}
    match = {"rules": rules, "run_id": f"run-{name}", "dataset_version": "ds", "problems": [], "path": {"score_min": score_min}}
    run = {"limits": {"score_min": score_min}, "run_name": name, "problems": []}
    return make_run(con, index=index, store="why", match_set_id=f"ms-{name}", run_id=f"run-{name}", run_name=name, dataset_version="ds", match=match, run=run, lock_folder=None)

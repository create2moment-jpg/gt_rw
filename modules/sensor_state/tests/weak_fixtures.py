"""A synthetic store for the weak spot finder: many small recordings with a PLANTED weakness (or none), built straight as tables.

Planted in run A: cars hidden by traffic at 20 to 40 m are mostly missed; large vehicles in a lane next to ours are often missed; a
false-box pattern in our way at night. Run B (``fix_hidden``) finds the hidden cars again and loses a few pedestrians. All draws are
per label and fixed by the seed, so two runs differ only where the rule says."""

from __future__ import annotations

import json
from typing import Any

import duckdb
import numpy as np
from metrics_fixtures import NS, B, F, I, S, _table

from sensor_state.metrics.rows import Run, make_run


def planted_run(*, n_rec: int = 40, frames: int = 8, per_frame: int = 12, seed: int = 1, plant: bool = True, fix_hidden: bool = False, break_peds: bool = False,
                name: str = "A", index: int = 0, only_recordings: int | None = None) -> Run:
    rng = np.random.default_rng(seed)  # the world: the same for every run of the same seed
    run_rng = np.random.default_rng(seed + 1000)
    recs = [f"rec{r:03d}" for r in range(n_rec)]
    night = {r: bool(rng.random() < 0.3) for r in recs}
    rec_rows = [{"recording_key": r, "start_ns": 0, "duration_s": 10.0, "n_frames": frames, "label_kind": "manual", "time_of_day": "Night" if night[r] else "Day",
                 "precipitation": "None", "is_tunnel": "no", "is_intersection": "no", "is_roundabout": "no", "meta_json": json.dumps({"map": {}}),
                 "road_type": "urban"} for r in recs]
    frame_rows, obj_rows, pred_rows, path_rows, rf_rows, match_rows = [], [], [], [], [], []
    for r in recs:
        for f in range(frames):
            fk = f"{r}-f{f}"
            ego = float(rng.uniform(5, 25))
            yaw = float(rng.choice([0.5, 0.5, 0.5, 8.0]))
            frame_rows.append({"frame_key": fk, "recording_key": r, "frame_clock": "tai", "frame_index": f, "frame_time_ns": NS * f, "labelled": True, "gap_s": 0.5,
                               "ego_speed_m_s": ego, "ego_yaw_rate_deg_s": yaw})
            rf_rows.append({"recording_key": r, "prediction_time_ns": NS * f, "frame_key": fk, "link_offset_ms": 0.0, "link_status": "ok", "n_predictions": 0})
            npred = 0
            for i in range(per_frame):
                cls = str(rng.choice(["PassengerCar", "LargeVehicle", "Pedestrian"], p=[0.55, 0.25, 0.2]))
                dist = float(rng.uniform(5, 90))
                vis = str(rng.choice(["visible", "hidden_by_traffic", "partly_visible"], p=[0.6, 0.25, 0.15]))
                place = str(rng.choice(["lane", "beside", "across"], p=[0.6, 0.3, 0.1]))
                lane_rel = int(rng.choice([0, 1, -1], p=[0.5, 0.25, 0.25])) if place == "lane" else None
                in_path = bool(place == "lane" and lane_rel == 0 and rng.random() < 0.7)
                u, u2 = float(rng.random()), float(run_rng.random())
                p_miss = 0.05 + (0.08 if plant and dist > 70 else 0.0)
                if plant and cls == "PassengerCar" and vis == "hidden_by_traffic" and 20 <= dist < 40 and not fix_hidden:
                    p_miss = 0.85
                if plant and cls == "LargeVehicle" and place == "lane" and lane_rel in (1, -1):
                    p_miss = 0.6
                if break_peds and cls == "Pedestrian" and u2 < 0.5:
                    p_miss = 0.9
                ok, pk = f"{fk}-o{i}", f"{fk}-p{i}"
                x = dist
                y = float(rng.uniform(-8, 8))
                obj_rows.append({"object_key": ok, "frame_key": fk, "recording_key": r, "track_key": ok, "kind": "object", "class": cls, "x_m": x, "y_m": y,
                                 "distance_m": dist, "bearing_deg": float(np.degrees(np.arctan2(y, x))), "road_place": place, "lane_rel": lane_rel,
                                 "in_ego_path": in_path, "length_m": 4.5 if cls == "PassengerCar" else 10.0 if cls == "LargeVehicle" else 0.8, "speed_m_s": float(rng.uniform(0, 20)),
                                 "ego_speed_m_s": ego, "ego_yaw_rate_deg_s": yaw, "camera_visibility": vis, "direction": str(rng.choice(["same", "oncoming", "standing"])),
                                 "radar_points": int(rng.integers(0, 8)), "lidar_points": int(rng.integers(0, 300)), "label_occlusion": float(rng.random()),
                                 "track_age_s": float(rng.uniform(0, 5)), "frame_index": f, "frame_time_ns": NS * f, "label_kind": "manual",
                                 "time_of_day": "Night" if night[r] else "Day", "precipitation": "None", "road_type": "urban", "meta_json": json.dumps({"map": {}})})
                hit = u >= p_miss
                base = {"rule_id": "strict", "recording_key": r, "frame_key": fk}
                if hit:
                    pred_rows.append({"prediction_key": pk, "recording_key": r, "prediction_time_ns": NS * f, "pred_index": npred, "score": 0.8, "pred_class": cls,
                                      "pred_source_class": "x", "pred_x_m": x, "pred_y_m": y, "pred_z_m": 0.0, "pred_length_m": 4.0, "pred_width_m": 2.0, "pred_height_m": 1.5,
                                      "pred_yaw_deg": 0.0, "pred_vx_m_s": 1.0, "pred_vy_m_s": 0.0, "pred_track_id": npred, "pred_distance_m": dist})
                    path_rows.append({"prediction_key": pk, "pred_path_status": "ok", "pred_path_offset_m": None, "pred_path_distance_m": None, "pred_path_beyond_m": 0.0,
                                      "pred_road_place": place, "pred_lane_rel": lane_rel, "pred_in_ego_path": in_path, "pred_heading_to_path_deg": 0.0})
                    npred += 1
                    match_rows.append({**base, "object_key": ok, "prediction_key": pk, "result": "hit", "score": 0.8, "match_distance_m": 0.5, "x_error_m": 0.2, "y_error_m": 0.2,
                                       "speed_error_m_s": 0.0, "vx_error_m_s": 0.1, "vy_error_m_s": 0.1, "yaw_error_deg": 1.0, "length_error_m": 0.0})
                else:
                    match_rows.append({**base, "object_key": ok, "prediction_key": None, "result": "miss", "score": None, "match_distance_m": None, "x_error_m": None,
                                       "y_error_m": None, "speed_error_m_s": None, "vx_error_m_s": None, "vy_error_m_s": None, "yaw_error_deg": None, "length_error_m": None})
            # false boxes: a few anywhere, many in our way at night (planted)
            fps = []
            if rng.random() < 0.06:
                fps.append(("PassengerCar", False, float(rng.uniform(10, 80))))
            if plant and night[r] and rng.random() < 0.6:
                fps.append(("PassengerCar", True, float(rng.uniform(15, 50))))
            for j, (cls, in_path, dist) in enumerate(fps):
                pk = f"{fk}-fp{j}"
                place = "lane" if in_path else str(rng.choice(["lane", "beside", "across"], p=[0.6, 0.3, 0.1]))  # like a label, except the planted pattern
                lane_rel = 0 if in_path else (int(rng.choice([0, 1, -1], p=[0.5, 0.25, 0.25])) if place == "lane" else None)
                in_path = in_path or bool(place == "lane" and lane_rel == 0 and rng.random() < 0.7)
                pred_rows.append({"prediction_key": pk, "recording_key": r, "prediction_time_ns": NS * f, "pred_index": npred, "score": 0.7, "pred_class": cls, "pred_source_class": "x",
                                  "pred_x_m": dist, "pred_y_m": float(rng.uniform(-8, 8)), "pred_z_m": 0.0, "pred_length_m": 4.0, "pred_width_m": 2.0, "pred_height_m": 1.5, "pred_yaw_deg": 0.0,
                                  "pred_vx_m_s": 1.0, "pred_vy_m_s": 0.0, "pred_track_id": 900 + npred, "pred_distance_m": dist})
                path_rows.append({"prediction_key": pk, "pred_path_status": "ok", "pred_path_offset_m": None, "pred_path_distance_m": None, "pred_path_beyond_m": 0.0,
                                  "pred_road_place": place, "pred_lane_rel": lane_rel, "pred_in_ego_path": in_path, "pred_heading_to_path_deg": 0.0})
                npred += 1
                match_rows.append({"rule_id": "strict", "recording_key": r, "frame_key": fk, "object_key": None, "prediction_key": pk, "result": "false", "score": 0.7,
                                   "match_distance_m": None, "x_error_m": None, "y_error_m": None, "speed_error_m_s": None, "vx_error_m_s": None, "vy_error_m_s": None,
                                   "yaw_error_deg": None, "length_error_m": None})
    if only_recordings is not None:
        keep = set(recs[:only_recordings])
        frame_rows, obj_rows, pred_rows, rf_rows, match_rows = (
            [x for x in rows if x["recording_key"] in keep] for rows in (frame_rows, obj_rows, pred_rows, rf_rows, match_rows))
        path_rows = [x for x in path_rows if x["prediction_key"].split("-")[0] in keep]
        rec_rows = [x for x in rec_rows if x["recording_key"] in keep]
    con = duckdb.connect()
    _table(con, "recording", {"recording_key": S, "start_ns": I, "duration_s": F, "n_frames": I, "label_kind": S, "time_of_day": S, "precipitation": S, "is_tunnel": S,
                              "is_intersection": S, "is_roundabout": S, "meta_json": S, "road_type": S}, rec_rows)
    _table(con, "frame", {"frame_key": S, "recording_key": S, "frame_clock": S, "frame_index": I, "frame_time_ns": I, "labelled": B, "gap_s": F, "ego_speed_m_s": F,
                          "ego_yaw_rate_deg_s": F}, frame_rows)
    _table(con, "objects", {"object_key": S, "frame_key": S, "recording_key": S, "track_key": S, "kind": S, "class": S, "x_m": F, "y_m": F, "distance_m": F, "bearing_deg": F,
                            "road_place": S, "lane_rel": I, "in_ego_path": B, "length_m": F, "speed_m_s": F, "ego_speed_m_s": F, "ego_yaw_rate_deg_s": F, "camera_visibility": S,
                            "direction": S, "radar_points": I, "lidar_points": I, "label_occlusion": F, "track_age_s": F, "frame_index": I, "frame_time_ns": I, "label_kind": S,
                            "time_of_day": S, "precipitation": S, "road_type": S, "meta_json": S}, obj_rows)
    _table(con, "prediction", {"prediction_key": S, "recording_key": S, "prediction_time_ns": I, "pred_index": I, "score": F, "pred_class": S, "pred_source_class": S, "pred_x_m": F,
                               "pred_y_m": F, "pred_z_m": F, "pred_length_m": F, "pred_width_m": F, "pred_height_m": F, "pred_yaw_deg": F, "pred_vx_m_s": F, "pred_vy_m_s": F,
                               "pred_track_id": I, "pred_distance_m": F}, pred_rows)
    _table(con, "prediction_path", {"prediction_key": S, "pred_path_status": S, "pred_path_offset_m": F, "pred_path_distance_m": F, "pred_path_beyond_m": F, "pred_road_place": S,
                                    "pred_lane_rel": I, "pred_in_ego_path": B, "pred_heading_to_path_deg": F}, path_rows)
    _table(con, "run_frame", {"recording_key": S, "prediction_time_ns": I, "frame_key": S, "link_offset_ms": F, "link_status": S, "n_predictions": I}, rf_rows)
    _table(con, "match", {"rule_id": S, "recording_key": S, "frame_key": S, "object_key": S, "prediction_key": S, "result": S, "score": F, "match_distance_m": F, "x_error_m": F,
                          "y_error_m": F, "speed_error_m_s": F, "vx_error_m_s": F, "vy_error_m_s": F, "yaw_error_deg": F, "length_error_m": F}, match_rows)
    rules: dict[str, Any] = {"strict": {"id": "strict", "distance_m": 2.0, "same_class": True, "score_min": 0.3, "by_class": {}, "strategy": "greedy_center_bev"}}
    match = {"rules": rules, "run_id": f"run-{name}", "dataset_version": "ds", "problems": [], "path": {"score_min": 0.05}}
    run = {"limits": {"score_min": 0.05}, "run_name": name, "problems": []}
    return make_run(con, index=index, store="planted", match_set_id=f"ms-{name}", run_id=f"run-{name}", run_name=name, dataset_version="ds", match=match, run=run, lock_folder=None)

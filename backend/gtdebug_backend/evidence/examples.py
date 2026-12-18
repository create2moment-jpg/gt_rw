"""Example queries for the Query & Cohorts tab (served by GET /api/x/evidence/examples; every one is executed by
the tests against the synthetic fixture). Model and match config are picked by sub-select so the examples run on
any dataset version; `where` (when present) is the cohort predicate to send to cohort-eval.

The SQL runs unchanged, with the same results, on both evidence stores (SQLite and DuckDB): distance bins use
``CAST(trunc(x) AS INT)`` (DuckDB's CAST rounds, SQLite's truncates) and shares use ``AVG(CAST(cond AS INT))``
(DuckDB has no AVG over booleans). Every ORDER BY ends in a unique key, so ties come back in the same
order on both."""
from __future__ import annotations

M = "(SELECT model_id FROM model ORDER BY model_id LIMIT 1)"
C = "(SELECT match_config_id FROM match_config ORDER BY match_config_id LIMIT 1)"

EXAMPLES: list[dict] = [
    {"id": "left_30m_tv", "category": "population", "title": "Objects left of ego within 30 m in a TV camera FoV",
     "where": "side = 'left' AND distance_m < 30 AND in_tv_fov = 1",
     "sql": "SELECT seq_id, frame_index, gt_id, class, distance_m, azimuth_deg, cams_visible\nFROM object_state\n"
            "WHERE side = 'left' AND distance_m < 30 AND in_tv_fov = 1 AND ignore = 0\nORDER BY distance_m, obj_key"},
    {"id": "cars_far_lidar", "category": "population", "title": "Cars beyond 30 m with more than 5 lidar points",
     "where": "class = 'car' AND distance_m > 30 AND lidar_points_in_gt_box > 5",
     "sql": "SELECT seq_id, frame_index, gt_id, distance_m, lidar_points_in_gt_box\nFROM object_state\n"
            "WHERE class = 'car' AND distance_m > 30 AND lidar_points_in_gt_box > 5"},
    {"id": "brief_example", "category": "population", "title": "Brief §9: cars, > 5 lidar points, > 30 m, ego yaw rate > 15 deg/s",
     "where": "class = 'car' AND lidar_points_in_gt_box > 5 AND distance_m > 30 AND abs(ego_yaw_rate_deg_s) > 15",
     "sql": "SELECT * FROM object_state\nWHERE class = 'car' AND lidar_points_in_gt_box > 5 AND distance_m > 30\n"
            "  AND abs(ego_yaw_rate_deg_s) > 15"},
    {"id": "fp_high_yaw", "category": "fp", "title": "FPs at high ego yaw rate (top decile of |yaw rate|)",
     "sql": "SELECT seq_id, frame_index, det_id, class, score, category, ego_yaw_rate_deg_s, model_id\nFROM fp_forensics\n"
            "WHERE abs(ego_yaw_rate_deg_s) >= (SELECT abs(ego_yaw_rate_deg_s) FROM frame_state\n"
            "  WHERE ego_yaw_rate_deg_s IS NOT NULL ORDER BY abs(ego_yaw_rate_deg_s) DESC\n"
            "  LIMIT 1 OFFSET (SELECT COUNT(*) / 10 FROM frame_state))\nORDER BY score DESC, eval_key"},
    {"id": "recall_by_class_distance", "category": "metrics", "title": "Recall by class and 10 m distance bin (first model)",
     "sql": f"SELECT class, CAST(trunc(distance_m / 10) AS INT) * 10 AS dist_bin_m, COUNT(*) AS n_gt,\n"
            f"  ROUND(AVG(CAST(status = 'TP' AS INT)), 3) AS recall\nFROM gt_eval\nWHERE model_id = {M} AND match_config_id = {C}\n"
            "GROUP BY class, dist_bin_m ORDER BY class, dist_bin_m"},
    {"id": "fp_categories", "category": "fp", "title": "FP categories per model",
     "sql": "SELECT model_id, category, COUNT(*) AS n, ROUND(AVG(score), 3) AS mean_score\nFROM fp_forensics\n"
            "GROUP BY model_id, category ORDER BY model_id, n DESC, category"},
    {"id": "ghost_tracks", "category": "fp", "title": "Ghost tracks: predicted tracks that are never TP",
     "sql": "SELECT model_id, seq_id, pred_track_id, MAX(track_lifetime_frames) AS frames, MAX(score) AS max_score,\n"
            "  MIN(frame_index) AS first_frame\nFROM fp_forensics WHERE category = 'ghost_track'\n"
            "GROUP BY model_id, seq_id, pred_track_id ORDER BY frames DESC, model_id, seq_id, pred_track_id"},
    {"id": "persistent_fps", "category": "fp", "title": "Longest persistent FP runs",
     "sql": "SELECT model_id, seq_id, frame_index, det_id, pred_track_id, fp_run_frames, fp_run_position, score, hypotheses\n"
            "FROM fp_forensics WHERE category = 'persistent'\nORDER BY fp_run_frames DESC, score DESC, eval_key"},
    {"id": "duplicates", "category": "fp", "title": "Duplicate predictions and their distance to the TP",
     "sql": "SELECT model_id, seq_id, frame_index, det_id, class, score, nearest_gt_dist_m\nFROM fp_forensics\n"
            "WHERE category = 'duplicate' ORDER BY score DESC, eval_key"},
    {"id": "high_conf_fps", "category": "fp", "title": "Highest-confidence FPs with context",
     "sql": "SELECT model_id, seq_id, frame_index, det_id, class, score, category, hypotheses, distance_m,\n"
            "  cams_visible, nearby_gt_count\nFROM fp_forensics ORDER BY score DESC, eval_key LIMIT 50"},
    {"id": "background_far", "category": "fp", "title": "Background FPs (no GT within 4 m) beyond 50 m",
     "sql": "SELECT model_id, seq_id, frame_index, det_id, score, distance_m, nearest_gt_dist_m\nFROM fp_forensics\n"
            "WHERE hyp_background = 1 AND distance_m > 50 ORDER BY score DESC, eval_key"},
    {"id": "fn_occluded", "category": "fn", "title": "Missed objects that are partly occluded (geometric proxy > 0.3)",
     "where": "occlusion_fraction > 0.3",
     "sql": "SELECT model_id, seq_id, frame_index, gt_id, class, distance_m, occlusion_fraction\nFROM gt_eval\n"
            "WHERE status = 'FN' AND occlusion_fraction > 0.3 ORDER BY occlusion_fraction DESC, eval_key"},
    {"id": "fn_out_of_view", "category": "fn", "title": "Missed objects outside every camera FoV",
     "where": "cams_visible = 0",
     "sql": "SELECT model_id, seq_id, frame_index, gt_id, class, distance_m, azimuth_deg\nFROM gt_eval\n"
            "WHERE status = 'FN' AND cams_visible = 0"},
    {"id": "loc_err_by_distance", "category": "metrics", "title": "Localisation / velocity / yaw error by 20 m bin",
     "sql": "SELECT model_id, CAST(trunc(distance_m / 20) AS INT) * 20 AS dist_bin_m, COUNT(*) AS tp,\n"
            "  ROUND(AVG(loc_err_m), 3) AS loc_err_m, ROUND(AVG(vel_err_m_s), 3) AS vel_err_m_s,\n"
            "  ROUND(AVG(yaw_err_deg), 2) AS yaw_err_deg\nFROM evaluation_record WHERE status = 'TP'\n"
            "GROUP BY model_id, dist_bin_m ORDER BY model_id, dist_bin_m"},
    {"id": "post_occlusion_recall", "category": "tracking", "title": "Recall on post-occlusion recovery frames vs others",
     "where": "post_occlusion = 1",
     "sql": "SELECT model_id, post_occlusion, COUNT(*) AS n_gt, ROUND(AVG(CAST(status = 'TP' AS INT)), 3) AS recall\n"
            "FROM gt_eval\n"
            "WHERE post_occlusion IS NOT NULL GROUP BY model_id, post_occlusion ORDER BY model_id, post_occlusion"},
    {"id": "young_tracks", "category": "tracking", "title": "Recall in the first 0.5 s of a GT track",
     "where": "track_age_s < 0.5",
     "sql": "SELECT model_id, track_age_s < 0.5 AS young, COUNT(*) AS n_gt,\n"
            "  ROUND(AVG(CAST(status = 'TP' AS INT)), 3) AS recall\n"
            "FROM gt_eval GROUP BY model_id, young ORDER BY model_id, young"},
    {"id": "id_switches", "category": "tracking", "title": "ID switches with GT track and frame",
     "sql": "SELECT model_id, seq_id, frame_index, gt_track_id, pred_track_id, det_id\nFROM evaluation_record\n"
            "WHERE id_switch = 1 ORDER BY model_id, seq_id, frame_index, det_id"},
    {"id": "long_tracks_gaps", "category": "tracking", "title": "GT tracks with observation gaps or occlusion episodes",
     "sql": "SELECT seq_id, track_id, class, num_frames, age_s, num_gaps, max_gap_frames, occlusion_episodes,\n"
            "  longest_occlusion_s, recovered_after_occlusion\nFROM track_state\n"
            "WHERE num_gaps > 0 OR occlusion_episodes > 0 ORDER BY age_s DESC, seq_id, track_id"},
    {"id": "dense_frames", "category": "scene", "title": "Densest frames and their FP counts",
     "sql": "SELECT f.seq_id, f.frame_index, f.num_gt, f.ego_speed_m_s,\n"
            "  (SELECT COUNT(*) FROM fp_forensics x WHERE x.seq_id = f.seq_id AND x.frame_index = f.frame_index) AS fps\n"
            "FROM frame_state f ORDER BY f.num_gt DESC, f.seq_id, f.frame_index LIMIT 20"},
    {"id": "frame_timing", "category": "scene", "title": "Frame timing: intervals and sampling frequency",
     "sql": "SELECT seq_id, MIN(frame_interval_s) AS min_dt_s, MAX(frame_interval_s) AS max_dt_s,\n"
            "  ROUND(AVG(sampling_frequency_hz), 3) AS mean_hz, COUNT(*) AS frames\nFROM frame_state GROUP BY seq_id ORDER BY seq_id"},
    {"id": "scenes", "category": "scene", "title": "Scene state (ego motion, density, static share)",
     "sql": "SELECT * FROM scene_state"},
    {"id": "model_compare_recall", "category": "metrics", "title": "Recall per model on the same GT boxes (beyond 50 m)",
     "where": "distance_m > 50",
     "sql": f"SELECT model_id, COUNT(*) AS n_gt, SUM(status = 'TP') AS tp,\n"
            f"  ROUND(AVG(CAST(status = 'TP' AS INT)), 3) AS recall\n"
            f"FROM gt_eval WHERE distance_m > 50 AND match_config_id = {C}\nGROUP BY model_id ORDER BY model_id"},
    {"id": "regressions", "category": "metrics", "title": "GT boxes TP for one model and FN for another",
     "sql": "SELECT a.model_id AS tp_model, b.model_id AS fn_model, o.seq_id, o.frame_index, o.gt_id, o.class, o.distance_m\n"
            "FROM evaluation_record a JOIN evaluation_record b\n"
            "  ON b.obj_key = a.obj_key AND b.match_config_id = a.match_config_id AND b.model_id <> a.model_id\n"
            "JOIN object_state o ON o.obj_key = a.obj_key\nWHERE a.status = 'TP' AND b.status = 'FN'\n"
            "ORDER BY a.obj_key, a.match_config_id, a.model_id, b.model_id LIMIT 200"},
    {"id": "slot_kind_fp_rate", "category": "fp", "title": "FP rate by query slot kind",
     "sql": "SELECT e.model_id, p.slot_kind, COUNT(*) AS decided, ROUND(AVG(CAST(e.status = 'FP' AS INT)), 3) AS fp_rate\n"
            "FROM evaluation_record e JOIN prediction p ON p.pred_key = e.pred_key\n"
            "WHERE e.status IN ('TP', 'FP') GROUP BY e.model_id, p.slot_kind ORDER BY e.model_id, p.slot_kind"},
    {"id": "sensor_disagreement", "category": "fp", "title": "FPs where camera and lidar (radar when there is no lidar) disagree",
     "sql": "SELECT model_id, seq_id, frame_index, det_id, score, cams_visible, lidar_points_in_pred_box, radar_points_in_pred_box\nFROM fp_forensics\n"
            "WHERE sensor_disagreement = 1 ORDER BY score DESC, eval_key"},
    {"id": "manual_vs_auto", "category": "population", "title": "Manual vs automatic labels: counts and distance",
     "where": "manual = 1",
     "sql": "SELECT manual, class, COUNT(*) AS n, ROUND(AVG(distance_m), 1) AS mean_distance_m\nFROM object_state\n"
            "WHERE ignore = 0 GROUP BY manual, class ORDER BY manual, class"},
    {"id": "provenance", "category": "meta", "title": "Provenance: versions, sources, stage cache keys",
     "sql": "SELECT key, value_json FROM provenance"},
    {"id": "fp_clusters", "category": "fp", "title": "FP clusters by trace signature (needs --signatures)",
     "sql": "SELECT s.model_id, s.cluster_rank, s.cluster_id, s.cluster_label, COUNT(*) AS n_fp,\n"
            "  ROUND(AVG(CAST(s.kind = 'measured' AS INT)), 2) AS measured_share,\n"
            "  ROUND(AVG(f.distance_m), 1) AS mean_distance_m,\n"
            "  ROUND(AVG(CAST(abs(f.ego_yaw_rate_deg_s) > 3 AS INT)), 2) AS turning_share\n"
            "FROM fp_signature s JOIN fp_forensics f ON f.eval_key = s.eval_key\n"
            f"WHERE s.match_config_id = {C}\nGROUP BY s.model_id, s.cluster_id, s.cluster_rank, s.cluster_label\n"
            "ORDER BY s.model_id, s.cluster_rank"},
    {"id": "fp_signature_factors", "category": "fp", "title": "Top backtrace factor per FP with the dominant sensor (needs --signatures)",
     "sql": "SELECT model_id, top_factor, dominant_sensor, slot_group, COUNT(*) AS n_fp,\n"
            "  ROUND(AVG(logit_margin_to_thr), 3) AS mean_logit_margin, ROUND(AVG(kept_by_boost), 2) AS kept_by_boost_share\n"
            f"FROM fp_signature WHERE match_config_id = {C}\nGROUP BY model_id, top_factor, dominant_sensor, slot_group\n"
            "ORDER BY n_fp DESC, model_id, top_factor, dominant_sensor, slot_group"},
    {"id": "fp_signature_radar_far", "category": "fp", "title": "Radar-driven FPs beyond 60 m with their frame ego motion (needs --signatures)",
     "sql": "SELECT s.model_id, s.seq_id, s.frame_index, s.det_id, p.score, p.distance_m, s.radar_ablation_drop,\n"
            "  s.radar_points_in_box, fs.ego_speed_m_s, fs.ego_yaw_rate_deg_s\nFROM fp_signature s\n"
            "JOIN prediction p ON p.pred_key = s.pred_key\n"
            "JOIN frame_state fs ON fs.seq_id = s.seq_id AND fs.frame_index = s.frame_index\n"
            "WHERE s.top_factor = 'radar_driven' AND p.distance_m > 60 ORDER BY p.score DESC, s.eval_key"},
    {"id": "matches_cost", "category": "meta", "title": "Match statuses and costs per configuration",
     "sql": "SELECT match_config_id, model_id, status, COUNT(*) AS n, ROUND(AVG(dist_m), 3) AS mean_dist_m\nFROM match\n"
            "GROUP BY match_config_id, model_id, status ORDER BY match_config_id, model_id, status"},
]

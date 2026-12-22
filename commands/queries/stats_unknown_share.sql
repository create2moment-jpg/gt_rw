-- title: Unknown share of the main facts
-- purpose: How much of each main fact is unknown (empty) for the labelled objects. Complete SELECT: it stands alone, reads facts only (label_v, frame_v) and needs no run.
-- read: One row per column. unknown_share 1 = never known (the sensor or the input is missing). Unknown is never counted as 0 or no.
SELECT 'object_motion' AS fact_group, 'speed_m_s' AS "column", count(*) AS objects, count(*) FILTER (WHERE speed_m_s IS NULL) AS unknown, round(count(*) FILTER (WHERE speed_m_s IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_motion' AS fact_group, 'direction' AS "column", count(*) AS objects, count(*) FILTER (WHERE direction IS NULL) AS unknown, round(count(*) FILTER (WHERE direction IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_path' AS fact_group, 'road_place' AS "column", count(*) AS objects, count(*) FILTER (WHERE road_place IS NULL) AS unknown, round(count(*) FILTER (WHERE road_place IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_path' AS fact_group, 'lane_rel' AS "column", count(*) AS objects, count(*) FILTER (WHERE lane_rel IS NULL) AS unknown, round(count(*) FILTER (WHERE lane_rel IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_path' AS fact_group, 'in_ego_path' AS "column", count(*) AS objects, count(*) FILTER (WHERE in_ego_path IS NULL) AS unknown, round(count(*) FILTER (WHERE in_ego_path IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_path' AS fact_group, 'path_distance_m' AS "column", count(*) AS objects, count(*) FILTER (WHERE path_distance_m IS NULL) AS unknown, round(count(*) FILTER (WHERE path_distance_m IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_radar' AS fact_group, 'radar_points' AS "column", count(*) AS objects, count(*) FILTER (WHERE radar_points IS NULL) AS unknown, round(count(*) FILTER (WHERE radar_points IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_radar' AS fact_group, 'radar_speed_diff_m_s' AS "column", count(*) AS objects, count(*) FILTER (WHERE radar_speed_diff_m_s IS NULL) AS unknown, round(count(*) FILTER (WHERE radar_speed_diff_m_s IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_lidar' AS fact_group, 'lidar_points' AS "column", count(*) AS objects, count(*) FILTER (WHERE lidar_points IS NULL) AS unknown, round(count(*) FILTER (WHERE lidar_points IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_camera' AS fact_group, 'best_camera' AS "column", count(*) AS objects, count(*) FILTER (WHERE best_camera IS NULL) AS unknown, round(count(*) FILTER (WHERE best_camera IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_camera' AS fact_group, 'outside_image_share' AS "column", count(*) AS objects, count(*) FILTER (WHERE outside_image_share IS NULL) AS unknown, round(count(*) FILTER (WHERE outside_image_share IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_visibility' AS fact_group, 'camera_visibility' AS "column", count(*) AS objects, count(*) FILTER (WHERE camera_visibility IS NULL) AS unknown, round(count(*) FILTER (WHERE camera_visibility IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_visibility' AS fact_group, 'hidden_by_traffic_share' AS "column", count(*) AS objects, count(*) FILTER (WHERE hidden_by_traffic_share IS NULL) AS unknown, round(count(*) FILTER (WHERE hidden_by_traffic_share IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_visibility' AS fact_group, 'confirmed_by_points' AS "column", count(*) AS objects, count(*) FILTER (WHERE confirmed_by_points IS NULL) AS unknown, round(count(*) FILTER (WHERE confirmed_by_points IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object_history' AS fact_group, 'seen_by' AS "column", count(*) AS objects, count(*) FILTER (WHERE seen_by IS NULL) AS unknown, round(count(*) FILTER (WHERE seen_by IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object' AS fact_group, 'label_occlusion' AS "column", count(*) AS objects, count(*) FILTER (WHERE label_occlusion IS NULL) AS unknown, round(count(*) FILTER (WHERE label_occlusion IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object' AS fact_group, 'class' AS "column", count(*) AS objects, count(*) FILTER (WHERE class IS NULL) AS unknown, round(count(*) FILTER (WHERE class IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
UNION ALL
SELECT 'object' AS fact_group, 'distance_m' AS "column", count(*) AS objects, count(*) FILTER (WHERE distance_m IS NULL) AS unknown, round(count(*) FILTER (WHERE distance_m IS NULL) * 1.0 / count(*), 3) AS unknown_share FROM label_v WHERE kind = 'object'
ORDER BY unknown_share DESC, fact_group, "column"

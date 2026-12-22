-- Question 3 (version 1): the cars ahead of us in our own lane. One row per label of an evaluated frame that is in the cohort
-- (who = TRUE) or whose membership cannot be decided (who = NULL: unknown). Rows with who = FALSE are not returned.
-- Rule for lane questions: never use lane_rel without road_place = 'lane' AND (IMPROVEMENTS.md A4).
-- Read: the joined view `objects` (through `objects_q`, which adds path_distance_m / path_beyond_m when the store has none)
-- and the table `match`. Parameter: $rule.
SELECT
    o.recording_key, o.object_key, o.track_key, o.distance_m, o.path_beyond_m, o.path_distance_source,
    (o.class = 'PassengerCar' AND o.road_place = 'lane' AND o.lane_rel = 0
        AND o.path_distance_m BETWEEN 0 AND 80) AS who,
    m.result, m.score AS pair_score, m.x_error_m, m.y_error_m, m.speed_error_m_s, m.yaw_error_deg
FROM objects_q AS o
JOIN match AS m ON m.object_key = o.object_key
WHERE o.kind = 'object' AND m.rule_id = $rule
  AND (o.class = 'PassengerCar' AND o.road_place = 'lane' AND o.lane_rel = 0
        AND o.path_distance_m BETWEEN 0 AND 80) IS NOT FALSE

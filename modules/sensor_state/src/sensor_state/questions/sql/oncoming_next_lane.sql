-- Question 1 (version 1): cars that come towards us in the next lane. who = TRUE / NULL (unknown) as in lead_cars_in_lane.
-- Parameter: $rule.
SELECT
    o.recording_key, o.object_key, o.track_key, o.distance_m, o.path_beyond_m, o.path_distance_source,
    (o.class = 'PassengerCar' AND o.direction = 'oncoming' AND o.road_place = 'lane' AND abs(o.lane_rel) = 1
        AND o.distance_m < 40) AS who,
    m.result, m.score AS pair_score, m.x_error_m, m.y_error_m, m.speed_error_m_s, m.yaw_error_deg
FROM objects_q AS o
JOIN match AS m ON m.object_key = o.object_key
WHERE o.kind = 'object' AND m.rule_id = $rule
  AND (o.class = 'PassengerCar' AND o.direction = 'oncoming' AND o.road_place = 'lane' AND abs(o.lane_rel) = 1
        AND o.distance_m < 40) IS NOT FALSE

-- Question 2 (version 1): cars in the next lane (left or right) that drive along our road: does the model get their heading
-- right? who = TRUE / NULL (unknown) as in lead_cars_in_lane; the share of sideways (45 to 135 degrees) and flipped (over 135)
-- heading errors is computed from yaw_error_deg of the hits. Parameter: $rule.
SELECT
    o.recording_key, o.object_key, o.track_key, o.distance_m, o.path_beyond_m, o.path_distance_source,
    (o.class = 'PassengerCar' AND o.road_place = 'lane' AND abs(o.lane_rel) = 1
        AND abs(o.heading_to_path_deg) < 15 AND o.distance_m < 40) AS who,
    m.result, m.score AS pair_score, m.x_error_m, m.y_error_m, m.speed_error_m_s, m.yaw_error_deg
FROM objects_q AS o
JOIN match AS m ON m.object_key = o.object_key
WHERE o.kind = 'object' AND m.rule_id = $rule
  AND (o.class = 'PassengerCar' AND o.road_place = 'lane' AND abs(o.lane_rel) = 1
        AND abs(o.heading_to_path_deg) < 15 AND o.distance_m < 40) IS NOT FALSE

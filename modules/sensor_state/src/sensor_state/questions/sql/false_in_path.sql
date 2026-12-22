-- Question 7 (version 1): false boxes in our way. One row per box without a label (result false, or below_score = a box under
-- the score limit, which an operating point below the limit counts) that is in the cohort (who = TRUE) or whose membership is
-- unknown (NULL). The path facts are those of the match set (`prediction_path`, DR-29). The frame time comes from the dataset
-- version. Parameter: $rule.
SELECT
    m.recording_key, m.prediction_key, p.pred_track_id, m.score, m.result, f.frame_time_ns, p.pred_distance_m,
    pp.pred_path_beyond_m,
    (pp.pred_in_ego_path AND pp.pred_path_distance_m BETWEEN 0 AND 60) AS who
FROM match AS m
JOIN prediction AS p ON p.prediction_key = m.prediction_key
JOIN prediction_path AS pp ON pp.prediction_key = m.prediction_key
JOIN frame AS f ON f.frame_key = m.frame_key
WHERE m.rule_id = $rule AND m.object_key IS NULL AND m.result IN ('false', 'below_score')
  AND (pp.pred_in_ego_path AND pp.pred_path_distance_m BETWEEN 0 AND 60) IS NOT FALSE

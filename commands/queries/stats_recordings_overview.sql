-- title: Recordings overview
-- purpose: What kinds of recordings the dataset has: road type, time of day, precipitation, with frames and objects. Complete SELECT: it stands alone, reads facts only (label_v, frame_v) and needs no run.
-- read: One row per combination: recordings, frames and labelled objects. A column that is NULL means the dataset does not tell it.
WITH n AS (SELECT recording_key, count(*) AS objects FROM label_v WHERE kind = 'object' GROUP BY recording_key)
SELECT r.road_type, r.time_of_day, r.precipitation, count(*) AS recordings, sum(r.n_frames) AS frames, sum(coalesce(n.objects, 0)) AS objects
FROM recording r LEFT JOIN n ON n.recording_key = r.recording_key
GROUP BY r.road_type, r.time_of_day, r.precipitation
ORDER BY recordings DESC, r.road_type, r.time_of_day, r.precipitation

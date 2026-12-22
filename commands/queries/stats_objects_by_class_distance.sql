-- title: Objects per class and distance band
-- purpose: How many labelled objects (and tracks, recordings) there are per class and distance band. Complete SELECT: it stands alone, reads facts only (label_v, frame_v) and needs no run.
-- read: One row per class and band (0-20, 20-40, 40-60, 60-80, 80+ m; unknown = no distance). Use it to see where a metric rests on few objects.
WITH o AS (SELECT *, CASE WHEN distance_m IS NULL THEN 'unknown' WHEN distance_m < 20 THEN '0-20' WHEN distance_m < 40 THEN '20-40' WHEN distance_m < 60 THEN '40-60' WHEN distance_m < 80 THEN '60-80' ELSE '80+' END AS band FROM label_v WHERE kind = 'object')
SELECT class, band, count(*) AS objects, count(DISTINCT track_key) AS tracks, count(DISTINCT recording_key) AS recordings
FROM o
GROUP BY class, band
ORDER BY class, CASE band WHEN '0-20' THEN 1 WHEN '20-40' THEN 2 WHEN '40-60' THEN 3 WHEN '60-80' THEN 4 WHEN '80+' THEN 5 ELSE 6 END

-- title: Camera visibility per class and distance
-- purpose: Share of objects the camera sees, sees partly, not at all (hidden by traffic, outside the image) or where it is unknown. Complete SELECT: it stands alone, reads facts only (label_v, frame_v) and needs no run.
-- read: One row per class and band. The shares add up to 1 with unknown_share. visible means not hidden by a labelled box (experimental fact).
WITH o AS (SELECT *, CASE WHEN distance_m IS NULL THEN 'unknown' WHEN distance_m < 20 THEN '0-20' WHEN distance_m < 40 THEN '20-40' WHEN distance_m < 60 THEN '40-60' WHEN distance_m < 80 THEN '60-80' ELSE '80+' END AS band FROM label_v WHERE kind = 'object')
SELECT class, band, count(*) AS objects,
       round(count(*) FILTER (WHERE camera_visibility = 'visible') * 1.0 / count(*), 3) AS visible_share,
       round(count(*) FILTER (WHERE camera_visibility = 'partly_visible') * 1.0 / count(*), 3) AS partly_visible_share,
       round(count(*) FILTER (WHERE camera_visibility = 'hidden_by_traffic') * 1.0 / count(*), 3) AS hidden_by_traffic_share,
       round(count(*) FILTER (WHERE camera_visibility = 'outside_view') * 1.0 / count(*), 3) AS outside_view_share,
       round(count(*) FILTER (WHERE camera_visibility IS NULL) * 1.0 / count(*), 3) AS unknown_share
FROM o
GROUP BY class, band
ORDER BY class, CASE band WHEN '0-20' THEN 1 WHEN '20-40' THEN 2 WHEN '40-60' THEN 3 WHEN '60-80' THEN 4 WHEN '80+' THEN 5 ELSE 6 END

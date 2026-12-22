-- title: Radar and lidar points per class and distance
-- purpose: How many radar and lidar points fall into the labelled boxes, per class and distance band. Complete SELECT: it stands alone, reads facts only (label_v, frame_v) and needs no run.
-- read: One row per class and band: median and mean points per object, share of objects without any point, share unknown (the sensor was not read).
WITH o AS (SELECT *, CASE WHEN distance_m IS NULL THEN 'unknown' WHEN distance_m < 20 THEN '0-20' WHEN distance_m < 40 THEN '20-40' WHEN distance_m < 60 THEN '40-60' WHEN distance_m < 80 THEN '60-80' ELSE '80+' END AS band FROM label_v WHERE kind = 'object')
SELECT class, band, count(*) AS objects,
       median(radar_points) AS radar_median, round(avg(radar_points), 1) AS radar_mean,
       round(count(*) FILTER (WHERE radar_points = 0) * 1.0 / count(*), 3) AS radar_zero_share,
       round(count(*) FILTER (WHERE radar_points IS NULL) * 1.0 / count(*), 3) AS radar_unknown_share,
       median(lidar_points) AS lidar_median, round(avg(lidar_points), 1) AS lidar_mean,
       round(count(*) FILTER (WHERE lidar_points = 0) * 1.0 / count(*), 3) AS lidar_zero_share,
       round(count(*) FILTER (WHERE lidar_points IS NULL) * 1.0 / count(*), 3) AS lidar_unknown_share
FROM o
GROUP BY class, band
ORDER BY class, CASE band WHEN '0-20' THEN 1 WHEN '20-40' THEN 2 WHEN '40-60' THEN 3 WHEN '60-80' THEN 4 WHEN '80+' THEN 5 ELSE 6 END

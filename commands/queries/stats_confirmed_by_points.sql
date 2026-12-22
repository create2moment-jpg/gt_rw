-- title: Hidden or outside objects confirmed by points
-- purpose: Objects the camera cannot see (hidden by traffic, or outside the image) that radar or lidar points confirm. Complete SELECT: it stands alone, reads facts only (label_v, frame_v) and needs no run.
-- read: One row per class and camera_visibility. confirmed = points in the box, not_confirmed = none, unknown = the points are not known. These are the objects only another sensor can find.
SELECT class, camera_visibility, count(*) AS objects,
       count(*) FILTER (WHERE confirmed_by_points IS TRUE) AS confirmed,
       count(*) FILTER (WHERE confirmed_by_points IS FALSE) AS not_confirmed,
       count(*) FILTER (WHERE confirmed_by_points IS NULL) AS unknown,
       round(count(*) FILTER (WHERE confirmed_by_points IS TRUE) * 1.0 / nullif(count(*) FILTER (WHERE confirmed_by_points IS NOT NULL), 0), 3) AS confirmed_share
FROM label_v
WHERE kind = 'object' AND camera_visibility IN ('hidden_by_traffic', 'outside_view')
GROUP BY class, camera_visibility
ORDER BY class, camera_visibility

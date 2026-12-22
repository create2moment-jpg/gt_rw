-- title: Pedestrians near our path
-- purpose: Pedestrians whose position is in the strip around the driven path, up to 40 m ahead.
-- by: distance
-- read: Pedestrians have no lane, so the strip around the path is the right fact. Few labels give wide ranges; AP is hidden below 20 labels.
class = 'Pedestrian' AND in_ego_path AND path_distance_m BETWEEN 0 AND 40

-- title: Trucks beside us
-- purpose: Large vehicles in the lane left or right of ego, within 30 m ahead or behind.
-- read: Recall of the neighbours that matter for a lane change. Position error is the first thing to read for long boxes.
class = 'LargeVehicle' AND road_place = 'lane' AND abs(lane_rel) = 1 AND abs(x_m) < 30

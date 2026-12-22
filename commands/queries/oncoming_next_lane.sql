-- title: Oncoming in the next lane
-- purpose: Objects and boxes in the lane left or right of ego that head against our path.
-- read: Look at "errors": the heading error shows flipped boxes (about 180 degrees), which the median hides.
road_place = 'lane' AND abs(lane_rel) = 1 AND abs(heading_to_path_deg) > 135

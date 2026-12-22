-- title: My lane on the highway
-- purpose: Objects and boxes in the lane ego drives in, in recordings that are fully on a highway.
-- by: class
-- read: Recall and precision for the lane ahead on highways. Recordings that are only partly highway count as unknown and widen the range ("if unknown counted").
on_highway AND road_place = 'lane' AND lane_rel = 0

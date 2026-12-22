-- title: Approaching an intersection
-- purpose: Objects and boxes ahead of ego in its path (up to 60 m) during the 10 seconds before ego reaches an intersection.
-- needs: facts per second (table frame_scene, from the scene stream of the dataset; without the stream the value is unknown and the output says why)
-- read: intersection_in_s is the time to the next intersection second. A frame with no value is unknown, not outside. The output counts the frames cut off by the end of the recording.
intersection_in_s > 0 AND intersection_in_s <= 10 AND in_ego_path AND path_distance_m BETWEEN 0 AND 60

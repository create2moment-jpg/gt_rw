-- title: Approaching an intersection
-- purpose: Objects and boxes ahead of ego in its path (up to 60 m), in recordings that have an intersection.
-- needs: facts per recording only; "just before the crossing" needs facts per second
-- read: A coarse answer: the whole recording counts, not only the seconds before the crossing.
at_intersection AND in_ego_path AND path_distance_m BETWEEN 0 AND 60

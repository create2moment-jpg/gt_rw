# Example queries for `sensor-state metrics`

Each file is a plain SQL condition (or a complete SELECT) with a comment header: `title`, `purpose`, optional `by`, `needs`, `read`.
A condition is the text after WHERE; a part may use any column of the label view (`label_v`) and the box view (`box_v`) with the same name.
The database decides what a part can answer: facts that boxes also have give recall, precision, F1, false boxes and AP; facts only labels have
(`lidar_points`, `camera_visibility`, `direction`, `track_key`) give recall only (`hidden_by_traffic`, `outside_camera_but_radar`).

Use: `python -m sensor_state.metrics --store STORE --file commands/queries/my_lane_highway.sql`, or a shipped name (`my_lane`, `near`, ...)
or text: `--where "road_place = 'lane' AND lane_rel = 0"`. Several parts are joined with AND. Unknown facts widen the range, they never count as outside.

Complete SELECTs (`worst_recordings`, `tracks_lost_after_found`) stand alone and read the view `match_v` (pairs of one rule with `hit` at the score limit).
The `stats_*` files are complete SELECTs on the facts (`label_v`, `frame_v`): they need a dataset version only and run on a store without a run.
`approaching_roundabout` and `approaching_intersection` use facts per second (table `frame_scene`: `roundabout_in_s`, `intersection_in_s`, the same
`_ago_s`, for ramp and tunnel too, `recording_left_s`): they need a store built with this version of the tool and, for values, a dataset with a scene
stream; without the stream the values are unknown and the output says why. The output also counts the frames that are less than 10 s before the end
of the recording (60 means "60 s or more, or none inside this recording"). `on_ramp` works per second with them and per recording without.

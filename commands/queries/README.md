# Example queries for `sensor-state metrics`

Each file is a plain SQL condition (or a complete SELECT) with a comment header: `title`, `purpose`, optional `by`, `needs`, `read`.
A condition is the text after WHERE; a part may use any column of the label view (`label_v`) and the box view (`box_v`) with the same name.
The database decides what a part can answer: facts that boxes also have give recall, precision, F1, false boxes and AP; facts only labels have
(`lidar_points`, `camera_visibility`, `direction`, `track_key`) give recall only (`hidden_by_traffic`, `outside_camera_but_radar`).

Use: `python -m sensor_state.metrics --store STORE --file commands/queries/my_lane_highway.sql`, or a shipped name (`my_lane`, `near`, ...)
or text: `--where "road_place = 'lane' AND lane_rel = 0"`. Several parts are joined with AND. Unknown facts widen the range, they never count as outside.

Complete SELECTs (`worst_recordings`, `tracks_lost_after_found`) stand alone and read the view `match_v` (pairs of one rule with `hit` at the score limit).
`approaching_roundabout` needs facts per second and is refused with a message until they exist.

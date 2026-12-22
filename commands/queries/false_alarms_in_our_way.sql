-- title: False alarms in our way
-- purpose: Boxes that reach into the strip around our path up to 60 m ahead. Read the false boxes and precision.
-- read: "false boxes per 100 frames" is the number to watch; "list false" (--list false) shows the boxes one by one.
in_ego_path AND path_distance_m BETWEEN 0 AND 60

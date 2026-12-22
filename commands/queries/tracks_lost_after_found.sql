-- title: Tracks lost after being found
-- purpose: Tracks (one object over time) that were found in some frame and missed in a later one: the run loses objects it already had.
-- read: One row per track. found_frames and lost_frames are counted in labelled frames; first_lost_ns is the first frame time (ns) after the first find at which the track is missed. A track found only once and then lost shows lost_frames > 0.
WITH labels AS (
    SELECT track_key, recording_key, frame_time_ns, bool_or(hit) AS found
    FROM match_v
    WHERE object_key IS NOT NULL AND track_key IS NOT NULL
    GROUP BY track_key, recording_key, frame_time_ns
), first_found AS (
    SELECT track_key, recording_key, min(frame_time_ns) FILTER (WHERE found) AS t0
    FROM labels GROUP BY track_key, recording_key
)
SELECT l.recording_key, l.track_key,
       count(*) FILTER (WHERE l.found)                                   AS found_frames,
       count(*) FILTER (WHERE NOT l.found AND l.frame_time_ns > f.t0)    AS lost_frames,
       min(l.frame_time_ns) FILTER (WHERE NOT l.found AND l.frame_time_ns > f.t0) AS first_lost_ns
FROM labels l JOIN first_found f USING (track_key, recording_key)
WHERE f.t0 IS NOT NULL
GROUP BY l.recording_key, l.track_key
HAVING count(*) FILTER (WHERE NOT l.found AND l.frame_time_ns > f.t0) > 0
ORDER BY lost_frames DESC, l.recording_key, l.track_key
LIMIT 50

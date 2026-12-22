-- Evaluated time per recording: evaluated labelled frames and the median gap between consecutive LABELLED frames of the recording
-- (hours = frames x median gap / 3600, IMPROVEMENTS.md C5). The gap is taken over all labelled frames of the dataset version before
-- the join with run_frame, so a frame the model skipped does not lengthen it and an unlabelled frame in between does not shorten it
-- (frame.gap_s is the time since the previous frame of any kind). Reads run_frame and the frame table. No parameter.
WITH labelled AS (
    SELECT frame_key, recording_key,
           (frame_time_ns - lag(frame_time_ns) OVER (PARTITION BY recording_key ORDER BY frame_time_ns)) / 1e9 AS gap_s
    FROM frame
    WHERE labelled
)
SELECT rf.recording_key, count(*) AS n_frames, median(l.gap_s) AS median_gap_s
FROM run_frame AS rf
JOIN labelled AS l ON l.frame_key = rf.frame_key
WHERE rf.link_status = 'ok'
GROUP BY rf.recording_key

-- title: Worst recordings
-- purpose: The recordings where most labels are missed, at the release score limit of the rule. Complete SELECT: it stands alone and takes no other selection.
-- read: One row per recording, worst first. missed and found are label counts, false_boxes counts boxes without a label. Start with the first rows and list their misses with --list misses.
SELECT recording_key,
       count(*) FILTER (WHERE object_key IS NOT NULL AND hit)       AS found,
       count(*) FILTER (WHERE object_key IS NOT NULL AND NOT hit)   AS missed,
       count(*) FILTER (WHERE object_key IS NULL AND score >= 0.3)  AS false_boxes
FROM match_v
GROUP BY recording_key
ORDER BY missed DESC, recording_key
LIMIT 20

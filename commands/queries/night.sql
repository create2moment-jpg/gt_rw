-- title: Night
-- purpose: Recordings at night. Recordings that say "mixed" or nothing are unknown, not day.
-- by: distance
-- read: Recall by distance band at night; far bands fall first.
CASE WHEN time_of_day = 'mixed' THEN NULL ELSE lower(time_of_day) = 'night' END

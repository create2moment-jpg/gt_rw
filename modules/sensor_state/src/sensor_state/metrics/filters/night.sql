-- title: Night
-- purpose: Recordings at night (unknown when the recording says mixed or nothing).
CASE WHEN time_of_day = 'mixed' THEN NULL ELSE lower(time_of_day) = 'night' END

-- title: Rain
-- purpose: Recordings with rain. Recordings that say "mixed" or nothing are unknown, not dry.
-- read: Compare with night.sql and with everything selected: the difference is the weather effect only if the same objects are present.
CASE WHEN precipitation = 'mixed' THEN NULL ELSE lower(precipitation) LIKE '%rain%' END

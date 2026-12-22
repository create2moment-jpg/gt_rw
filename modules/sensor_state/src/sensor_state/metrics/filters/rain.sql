-- title: Rain
-- purpose: Recordings with rain (the word of the recording, unknown when it says mixed or nothing).
CASE WHEN precipitation = 'mixed' THEN NULL ELSE lower(precipitation) LIKE '%rain%' END

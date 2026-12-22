-- title: Labeller occlusion against computed
-- purpose: Compares what the labeller says about occlusion (label_occlusion) with what the module computes from the labelled boxes (hidden_by_traffic_share). Complete SELECT: it stands alone, reads facts only (label_v, frame_v) and needs no run.
-- read: A cross table: both values in three steps (free below 0.2, partly 0.2 to 0.8, hidden from 0.8, unknown = no value; automatic labels have no labeller value). Large numbers off the diagonal show where they disagree.
WITH o AS (SELECT CASE WHEN label_occlusion IS NULL THEN 'unknown' WHEN label_occlusion < 0.2 THEN 'free' WHEN label_occlusion < 0.8 THEN 'partly' ELSE 'hidden' END AS labeller,
                  CASE WHEN hidden_by_traffic_share IS NULL THEN 'unknown' WHEN hidden_by_traffic_share < 0.2 THEN 'free' WHEN hidden_by_traffic_share < 0.8 THEN 'partly' ELSE 'hidden' END AS computed
           FROM label_v WHERE kind = 'object')
SELECT labeller, computed, count(*) AS objects, round(count(*) * 1.0 / sum(count(*)) OVER (), 4) AS share
FROM o
GROUP BY labeller, computed
ORDER BY labeller, computed

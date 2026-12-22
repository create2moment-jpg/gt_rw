# Error budget: where do we lose, and what is really hard?

**Status:** method tried on synthetic data (2026-12-21); no real result yet. **First use: 1v5r trifocal**, then the same steps for the GT model as a second run.
This is the original motivation of the whole activity and the first thing to do. Background: [CONCEPT.md](archive/CONCEPT.md), automation later: [OPTIMIZER.md](archive/OPTIMIZER.md).

## 1. The problem (owner)
We know precision and recall, but not where the next gain is. Which errors are only a strict rule, which are really hard, and why: hidden objects, few radar points, sensors that
disagree in time, ego or object turning? Today each such question needs new evaluation code and a new model run.

## 2. The method: one run, four moves

```mermaid
flowchart LR
    R["One model run<br/>saved once"] --> A["1 Relax<br/>is it a strict rule?"]
    A --> B["2 Remove<br/>how much does it cost?"]
    B --> C["3 Compare<br/>is this the real reason?"]
    C --> D["4 Intervene<br/>does the fix work?"]
```

| Move | Question | Needs the model again? |
|---|---|---|
| **1 Relax** | Which misses disappear with a lower score, any class, or a larger distance? | no |
| **2 Remove** | What is the score without hidden objects, without ego turning, ...? | no |
| **3 Compare** | Same range, same class: is turning still worse than straight? | no |
| **4 Intervene** | Change the input or model and look at the same objects | yes, on selected sequences |

## 3. Review of the idea
**Right:** relaxing separates "not seen" from "seen, but imprecise". These need completely different fixes, and one overall score hides the difference.

**To improve:**
- **Removing always raises the score.** Taking away hard cases makes any model look better. So also show the share: "turning is 5 % of the objects but 20 % of the misses".
  Only a share far above its size is interesting.
- **Reasons come together.** Far objects are also small, hidden and have few radar points. Move 3 compares like with like before we blame one of them.
- **Remove on both sides:** labels and predictions, otherwise the correct boxes turn into false objects.
- **Relaxing too much finds matches by luck.** In the trial, a score limit of 0.05 raised false objects from 181 to 7,339 in one run. A miss counts as "low score" only if a
  reachable threshold would fix it, so always show the added false objects next to it.
- **Comparing still does not prove a cause.** Only move 4 does.

## 4. Ideas for 1v5r and how to test them

| Suspected reason | Look at (moves 1-3) | Prove it (move 4) | If true |
|---|---|---|---|
| Measurement, not model | false objects outside the label range (F-154), boxes cut at 100 (F-67) | fix the rule, evaluate again | cleaner score, no training |
| Low score, but found | relax the score, count added false objects | threshold per class and range | calibration, loss weight |
| Radar and camera disagree in time | misses and speed error by object speed and ego turning. Radar is at least 80 ms old for Gen5 and 10 ms for Gen7 (model settings), covers 0.6 s, and points are not moved to the camera time (F-158) | shift radar points by speed and ego motion | motion compensation; use of `delta_t` |
| Too few radar points | misses by number of radar points, within the same range; count points **moved with the object**, otherwise moving objects look poorer ([SENSOR_STATE_CATALOGUE.md](archive/SENSOR_STATE_CATALOGUE.md), section 8) | run with radar switched off: does it matter? | longer radar history, radar queries |
| Hidden object | misses by occlusion, within the same range; found before it was hidden? | keep more memory | memory, longer history |
| Ego turns | same range and class, turning against straight | correct ego motion in memory and radar | motion compensation, more turning data |
| Object turns | speed and yaw error by object turn rate (from its track) | motion model with turn rate | motion input, loss |
| Too few examples | count the situation in the training data | train with more of it | data selection |

**For the GT model** the table stays the same; radar points become lidar points, and "longer history" becomes lidar accumulation. The reference lidar can also help 1v5r, as evidence
only: it tells "nothing to see" from "visible, but missed".

Caution: 1v5r is evaluated at about 2 frames per second but drives at about 15 (F-101). Conclusions on memory and time may differ in the car.

## 5. Trial on synthetic data
One command, five matching rules, two models, 36 s. The numbers only show that the method runs; they say nothing about the real model.

| Synthetic model | Objects | Missed | Fixed by lower score | by any class | by larger distance | by all together | Never seen |
|---|---|---|---|---|---|---|---|
| baseline | 1,855 | 80 | 66 | 35 | 28 | 77 | 3 |
| improved | 1,855 | 44 | 28 | 15 | 19 | 42 | 2 |

One miss can be fixed in several ways, so the columns do not add up.

## 6. Do it on the target
Works with the existing gt_rw code. `RUN` is a saved 1v5r run (bundle). It must contain boxes down to score 0.05 and labels.

```bash
python -B backend/gtdebug_backend/evidence/__main__.py materialize --runs RUN --dataset-version v1v5r_budget \
  --match dist=2,score=0.3 --match dist=2,score=0.05 --match dist=2,score=0.3,class_aware=0 \
  --match dist=4,score=0.3 --match dist=4,score=0.05,class_aware=0
```

Then paste this into Query & Cohorts (SQL):

```sql
WITH r AS (
  SELECT e.model_id, e.obj_key,
    MAX(CASE WHEN match_config_id='greedy_center_bev-d2-s0.3-ca'   AND status='TP' THEN 1 ELSE 0 END) AS strict_ok,
    MAX(CASE WHEN match_config_id='greedy_center_bev-d2-s0.05-ca'  AND status='TP' THEN 1 ELSE 0 END) AS low_score,
    MAX(CASE WHEN match_config_id='greedy_center_bev-d2-s0.3-cag'  AND status='TP' THEN 1 ELSE 0 END) AS wrong_class,
    MAX(CASE WHEN match_config_id='greedy_center_bev-d4-s0.3-ca'   AND status='TP' THEN 1 ELSE 0 END) AS wrong_place,
    MAX(CASE WHEN match_config_id='greedy_center_bev-d4-s0.05-cag' AND status='TP' THEN 1 ELSE 0 END) AS any_relaxed
  FROM evaluation_record e WHERE e.obj_key IS NOT NULL GROUP BY e.model_id, e.obj_key)
SELECT model_id, COUNT(*) AS objects, SUM(strict_ok) AS found, SUM(1-strict_ok) AS missed,
  SUM((1-strict_ok)*low_score) AS fixed_by_score, SUM((1-strict_ok)*wrong_class) AS fixed_by_class,
  SUM((1-strict_ok)*wrong_place) AS fixed_by_distance, SUM((1-strict_ok)*any_relaxed) AS fixed_by_all,
  SUM((1-strict_ok)*(1-any_relaxed)) AS really_not_seen
FROM r GROUP BY model_id
```

Share and like-for-like (example: hidden objects inside range steps):

```sql
SELECT CASE WHEN o.distance_m<30 THEN '0-30' WHEN o.distance_m<60 THEN '30-60' ELSE '60+' END AS range_m,
  CASE WHEN o.occlusion_fraction>0.5 THEN 'hidden' ELSE 'open' END AS view, COUNT(*) AS n,
  ROUND(100.0*SUM(CASE WHEN e.status='FN' THEN 1 ELSE 0 END)/COUNT(*),1) AS miss_pct
FROM object_state o JOIN evaluation_record e ON e.obj_key=o.obj_key
WHERE e.match_config_id='greedy_center_bev-d2-s0.3-ca' GROUP BY 1,2 ORDER BY 1,2
```

Replace the second `CASE` for other questions, for example `ABS(o.ego_yaw_rate_deg_s)>5`, `o.radar_points_in_gt_box=0`, `o.speed_m_s>15`.
With several models in one dataset version, also filter `e.model_id`.

## 7. Result we want
One page per model: strict score, what each relaxation solves, the share of each condition, like-for-like differences, and the **three reasons worth testing**. After the restructuring
this becomes one saved question set (D3a / D3), so both models get the same page.

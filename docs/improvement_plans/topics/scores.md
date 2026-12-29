# Scores: which ruler measures what

Applies to: all configs. Status: **facts read in the code, size of the effect not measured**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

## The three scores
| | Project mAP | evil F1 | Workbench |
|---|---|---|---|
| Match distance (box centre) | 0.5, 1, 2, 4 m, averaged | 1.0 m | 2 m by default; 0.5, 1, 4 m can be chosen |
| Score limit | none (all boxes, sorted) | the best precision x recall | chosen by the user |
| Boxes in ignore regions | counted false (tracking and the lidar-only config: removed) | not checked | counted false |
| Range | labels and boxes cut at the config's range | bins to 200 m | not applied yet; fix in work (branch eval-range) |

Code: `TC/:88-106`, `SD/metrics/detection_metric.py:770-795`, `evil/src/evil/config/configs/prototypes/dynamic_objects/offline_multimodal.yml:218-232, 287-289`.

![A car with rings of 0.5, 1, 2 and 4 m around the centre of its label and two detections](../../figures/match_distance.svg)

*Detection A is right for the workbench and evil. Detection B is right for the workbench only.*

**Consequence:** a box 1.5 m off is a hit for the workbench, and a miss plus a false box for evil. Never compare numbers of two scores. Every result names its score, distance and range.

## Details and what the older docs miss
- **Ignore regions in detection mAP.** Training does not push scores down near ignore boxes (`SD/fusion_head_loss.py:741-742`), with a wide polar
  tolerance (`:604-622`). The detection metric counts predictions there as false (`TC/:104`, `filter_predictions_in_ignore_regions=False`), while the
  tracking metric removes them (`TC/:106`). Only the lidar-only config switches the filter on (`SDT/model.py:422-423`, with a comment that says why).
  The workbench matcher copies the project and ignores ignore regions too (`SS/matching/greedy_center_bev.py`, module docstring). Docs know the
  mechanism (`07_inference_and_tracking.md` FP-5) but no OPP ranks it. Even with the filter on, the two criteria differ: training silences a
  prediction *near* a small ignore box, the metric filter only removes centres *inside* one.
- **F1 at 1 m absolute.** evil matches on centre distance with 0.9 = 1.0 m at the working point (`evil/.../dynamic_objects/offline_multimodal.yml:218-232,287-289`),
  threshold chosen by precision x recall (`:237-241`). The range-tolerant "elliptic" metric exists (`SD/metrics/detection_matcher.py:188-238`) but is
  only wired into the camera-only task subclass (`SD/task.py:1440-1465`), not into the fusion task.
- **Sensor-blind labels** (point 4 of the brainstorm of 2026-12-28).
- **Three caps and two score floors**: metric at 5e-5 (`TC/:282`), saver default 0.3 (`TC/:306`), night at 0.05 (`tools/sensor_state/overnight.py:71,382`).
  The night cannot reproduce project mAP exactly; it can reproduce F1 at any working point above 0.05.

## To decide by the owner
The target score (question 1 in `README.md`). Then it is frozen: no change of the rule while models are compared.

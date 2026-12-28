# R-7 GT-teacher data: dense pseudo labels and rate

Status and result: [README.md](README.md) of this folder. Class: data; L; certainty medium; see topics/gt_to_release.md.

## Plan
Not before R-1, R-2 and a gated teacher.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **Evidence.** [read in a paper by the study] 19.07 to 26.00 AP with 25k more teacher-labelled frames ([LiDAR pseudo labels](https://ar5iv.labs.arxiv.org/html/2208.07137), KITTI, one camera). Their extra frames are new scenes; ours would be neighbours of labelled frames. [H] smaller for us.
- **Control arm, required:** the same number of added frames, once as dense neighbours and once from new recordings. Without it a gain cannot be told from "more data".
- **Rule for weak teacher boxes:** they become ignore boxes, not background and not deleted (same reason as F-64). The teacher confidence comes from G-9, not from the frame score.
- **Distillation after R-7** is small beyond 20 m in the papers the study read ([CRKD](https://arxiv.org/html/2403.19104v1): +0.40 at 20-30 m): no reason to move it up.

## Prompt for Copilot (Terra)
Waits for: the teacher gate (`topics/gt_to_release.md`, L3), which needs the results of G-2 and G-9, and the results of R-1 and R-2. Prompt follows then.

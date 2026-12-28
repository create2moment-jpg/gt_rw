# GT model helps the release model

Applies to: GT and 1v5r. Status: **planned; blocked by the label stream (T5)**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

**Can the better GT model improve the release model? Yes, in this order.**

| Step | What | Why this order | Main risk | Gate |
|---|---|---|---|---|
| L1 | **Label QA**: run the GT model and the release model on the same labelled data; objects that both miss, and boxes both predict where no label is, are label-error candidates | needs no training, improves the ruler for everything else | the two models share training labels and the head, so they share blind spots: agreement is not truth | a human review of a sample per class before any label is changed (IF-04) |
| L2 | **Visibility-aware labels** (R-2): mark labels the release sensors cannot see as ignore | removes impossible targets before more labels are added | wrong visibility facts remove real targets | control set with zero new misses |
| L3 | **Dense pseudo labels**: GT model + offline tracker (G-3) labels the frames between the 2 Hz key frames, so the release model can train nearer its deployment rate | it is the only route to rate-correct training without new manual labels | interpolation errors in turns; teacher false boxes become student targets | teacher beats the existing auto labels on the manual subset (centre, size, yaw, recall), by an interval that excludes zero |
| L4 | **Hard-example mining** from release-model failures, on TRAIN data only | cheap once L1-L3 exist | mining on the 340 TEST sequences leaks the test set | the 340 are never mined, never pseudo-labelled |
| L5 | **Response distillation** (teacher boxes and scores as soft targets), then feature distillation | largest engineering cost, least certain | the student is pushed towards outputs its sensors cannot support; lidar-to-radar feature distillation is research | only after L2, so the student is not asked for invisible objects |

**Error reinforcement:** a pseudo label is the teacher's opinion. Three guards: keep manual labels as the only acceptance ruler; give pseudo labels
a lower loss weight than manual ones (the sample-weight path exists in the loss, `SD/fusion_head_loss.py:723-726`); use teacher *track* confidence,
not frame score, as the acceptance test, and turn rejected boxes into **ignore** boxes rather than background.

**Objects the release sensors cannot see:** the teacher has lidar. Without L2 the loop makes point 4 of the brainstorm of 2026-12-28 worse with every round.

**A practical blocker already known:** the GT configs read `label_dyo_ground_truth`, the release data carries `label_dyo` (handover T5). L1 needs
that solved first. It is a design task for the stronger model, as the handover says.

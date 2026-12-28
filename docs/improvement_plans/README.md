# Improvement plans

One place for every plan to make the models, the evaluation and the debugging better. Detailed, in three levels: this overview, a folder per config or topic, a file per plan. Every brainstorm leaves a dated entry.

```
improvement_plans/
  README.md            overview, rules, open questions
  configs/<config>/    README.md = status table; one file per plan (R-1, G-1 ...)
  topics/              scores, error budget, debugging, other heads, sensor state ...
  literature/          what we use today, what papers offer, verdict
  cards/               README.md = status table; one file per task card for Copilot
  brainstorms/         one dated file per brainstorm
```

**Now:** first one table of errors from the 340 TEST sequences, then at most two levers. Nothing here has been measured on a real model yet.

## Pages
| Page | Content |
|---|---|
| [configs/1v5r_release/README.md](configs/1v5r_release/README.md) | camera + 5 radars: R-1 to R-13 |
| [configs/gt_lidar_camera/README.md](configs/gt_lidar_camera/README.md) | GT model: G-1 to G-10 |
| [literature/README.md](literature/README.md) | literature studies and the verdict with the final ranking |
| [topics/functions.md](topics/functions.md) | AEB and other functions on the sensor state |
| [topics/scores.md](topics/scores.md) | why mAP, F1 and our numbers differ |
| [topics/error_budget.md](topics/error_budget.md) | which error costs most, and which plan follows from it |
| [topics/gt_to_release.md](topics/gt_to_release.md) | GT model improves the release model |
| [topics/debugging.md](topics/debugging.md) | from one wrong object to its cause |
| [topics/task_heads.md](topics/task_heads.md) | occupancy, road symbols, other heads |
| [topics/sensor_state.md](topics/sensor_state.md) | gaps SS-1 to SS-10, designs in `topics/designs/` |
| [topics/four_week_sequence.md](topics/four_week_sequence.md) | who does what, stop rules |
| [cards/README.md](cards/README.md) | task cards for Copilot, C1 to C10 |
| [brainstorms/](brainstorms/) | one file per brainstorm, newest date first |
| [Radar and false braking](../model_improvement/README.md) | older thread: vegetation, spray, radar quality (stays where it is) |

## How it is kept
1. After every brainstorm: a new file in `brainstorms/` (`_template.md`), and every idea goes to the folder of its config or topic: one file per plan (`_template_plan.md`), one row in that folder's README. Rejected ideas get a row with the reason.
   New config = new folder in `configs/`. A topic page that grows past about 100 lines becomes a folder the same way.
2. An ID (R-4, G-3, SS-2) is never reused. An idea is written once; other pages link to it.
3. The prediction is written **before** the test. The result goes into the plan file, the status only into the folder's README: score, distance, range, config, checkpoint, date.
4. Older ideas (OPP-xx in `../design_study/SUMMARY.md`, findings F-xx) are cited, not copied.
5. A plan that is chosen ends with a self-contained prompt for Copilot (form: `_template_plan.md`). Model changes are delivered as a change set, the reference stays read-only.
6. No recording names, places or vehicle numbers. The 340 TEST sequences are never used for training, mining or pseudo labels.

## Who
Plans, designs and reviews: Claude (Fable for concepts, Opus for critical code). Cards: Copilot on the target machine. Training and decisions: owner.

## Aliases
`SD/` = `xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/`, `TC/` = `.../multimodal/configs/model/sparse_detection_temporal/task_config.py`,
`SDT/` = `.../sparse_detection_temporal/model.py`, `S1/` = `.../sparse_detection_temporal_1v5r/model.py`, `R1/` = `.../release_temporal_1v5r/model.py`,
`GT/` = `.../sparse_detection_temporal_ground_truth/model.py`, `SS/` = `modules/sensor_state/src/sensor_state/`.
Cost: **S** = evaluation only, **M** = one training, **L** = three or more trainings.

## Open questions for the owner
1. Which exact artefact is "the release model" and how is it judged: `S1` or the two-task `R1`, torch or QNN, at which frame rate on the 340
   sequences, and by which score (evil F1 at 1 m, project mAP, or something else)?
2. Does the vehicle's radar interface deliver azimuth quality and the other fields (card R0)? A "no" closes most of W47-R.
3. What are the 340 TEST labels: share of manual vs auto, labelled range, and may they be corrected when the label QA finds errors?
4. Is there a trained GT checkpoint on the target, with which camera init, and may the GT model be run on the release data (T5)?
5. What training budget exists per week, and where (one A6000, several, or the cloud)? It decides whether "three seeds" is a plan or a wish.

# Improvement plans

One place for every plan to make the models, the evaluation and the debugging better. Detailed, in three levels: this overview, a folder per config or topic, a file per plan. Every brainstorm leaves a dated entry.

```
improvement_plans/
  README.md            overview, rules, open questions
  CONCERNS.md          every doubt, how to check it, what then
  GT_ROUTE.md          GT model: data check, build, train, accept; all prompts in order
  configs/<config>/    README.md = status table; one file per plan (R-1, G-1 ...)
  gt_full_power/       GT without restrictions: design, review, studies, prompts
  topics/              scores, error budget, debugging, other heads, sensor state ...
  literature/          what we use today, what papers offer, verdict
  cards/               README.md = status table; one file per task card for Copilot
  brainstorms/         one dated file per brainstorm
```

**What could be wrong? [CONCERNS.md](CONCERNS.md):** every doubt about data, model and evaluation, one by one, with its check, its fix and the gate that catches it next time.

**Improving the GT model? Start with [GT_ROUTE.md](GT_ROUTE.md):** checks, prompts, training rules on one page.

**Now:** first one table of errors from the 340 TEST sequences, then at most two levers. Nothing here has been measured on a real model yet.

## Pages
| Page | Content |
|---|---|
| [configs/1v5r_release/README.md](configs/1v5r_release/README.md) | camera + 5 radars: R-1 to R-13 |
| [configs/gt_lidar_camera/README.md](configs/gt_lidar_camera/README.md) | GT model: G-1 to G-10 |
| [gt_full_power/README.md](gt_full_power/README.md) | **GT without restrictions**: new systems, limits, roadmap FP-01 to FP-22 |
| [Dataset checks](../dataset_checks/README.md) | own stream: suspicions about the data, each with a check for the full dataset |
| [literature/README.md](literature/README.md) | literature studies and the verdict with the final ranking |
| [topics/functions.md](topics/functions.md) | AEB and other functions on the sensor state |
| [topics/scores.md](topics/scores.md) | why mAP, F1 and our numbers differ |
| [topics/error_budget.md](topics/error_budget.md) | which error costs most, and which plan follows from it |
| [topics/gt_to_release.md](topics/gt_to_release.md) | GT model improves the release model |
| [topics/speed.md](topics/speed.md) | make use of the A6000: what limits an evaluation, what to do in which order |
| [topics/debugging.md](topics/debugging.md) | from one wrong object to its cause |
| [topics/task_heads.md](topics/task_heads.md) | occupancy, road symbols, other heads |
| [topics/sensor_state.md](topics/sensor_state.md) | gaps SS-1 to SS-10, designs in `topics/designs/` |
| [topics/four_week_sequence.md](topics/four_week_sequence.md) | who does what, stop rules |
| [cards/README.md](cards/README.md) | task cards for Copilot, C1 to C10 |
| [brainstorms/](brainstorms/) | one file per brainstorm, newest date first |
| [Radar and false braking](../model_improvement/README.md) | older thread: vegetation, spray, radar quality (stays where it is) |

## Prompts
Every prompt is pasted as it is, one at a time. Conditions in full are in the linked file.

| Plan or card | Prompt | When / waits for |
|---|---|---|
| **Ready now** | | |
| [FP-03](gt_full_power/prompts/FP-03_lidar_clock.md) | yes | first of all; data only, tool is finished |
| [FP-01](gt_full_power/prompts/FP-01_facts.md) | P1, P2 | now |
| [FP-04](gt_full_power/prompts/FP-04_pose_and_counts.md) | yes | after FP-03 |
| [DC-4](../dataset_checks/DC-4_label_quality.md) | yes | now; label quality, data only |
| [FP-10](gt_full_power/prompts/FP-10_point_time.md) | P1, P2, P3 | build P1, P2 now; P3 (training) after DC-1 is confirmed |
| [FP-23](gt_full_power/prompts/FP-23_cleaner_training_data.md) | P1, P2, P3 | cleaner training data: build P2 now; P1 after DC-4; P3 training |
| [FP-05](gt_full_power/prompts/FP-05_label_team.md) | questions | owner to the label team |
| [Training job facts](CONCERNS.md#prompt-facts-of-a-training-job) | yes | now; log and config of the last GT training |
| [C1](cards/C1_gt_runtime_checks.md) | P1, P2 | before the first night |
| [C7](cards/C7_radar_pooling_axis_order.md) | yes | before the first night |
| [C6](cards/C6_project_evaluation_with_and_without_the_ignore_filter.md) | P1, P2 | after scene facts and a working rehearsal |
| [C3](cards/C3_the_same_predictions_under_the_existing_rules.md) | yes | first after the night |
| [C4](cards/C4_error_budget_tables.md) | P1, P2 | after C3 |
| [C2](cards/C2_saturation_and_cap_counts.md) | yes | after the night |
| [C9](cards/C9_centre_error_by_track_age.md) | yes | after the night |
| [C10](cards/C10_bounded_oracle_quality_score.md) | yes | after the night and C3 |
| [C5](cards/C5_radar_off_evaluation.md) | P1, P2 | after the night, another GPU night |
| [C8](cards/C8_score_with_layers_dropped.md) | yes | after the night, another GPU night |
| [R-1](configs/1v5r_release/R-1_score_gap.md) | in C3, C4, C6 |  |
| [G-1](configs/gt_lidar_camera/G-1_runtime_checks.md) | in C1 |  |
| [R-5](configs/1v5r_release/R-5_weight_averaging.md) | P1 | build now |
| [R-4](configs/1v5r_release/R-4_reference_refinement.md) | P1 | build now; train after C8, C9 |
| [R-8](configs/1v5r_release/R-8_quality_head_in_score.md) | P1 | build now; P2 follows after C10 |
| [R-9](configs/1v5r_release/R-9_radar_query_content.md) | P1 | after C7 |
| [G-3](configs/gt_lidar_camera/G-3_offline_tracking.md) | P1, P2 | build now; P3, P4 follow after the review |
| [G-9](configs/gt_lidar_camera/G-9_label_confidence.md) | P1 | build now; P2 waits for SS-3 and T5 |
| [G-6](configs/gt_lidar_camera/G-6_repairs_and_ema.md) | P1 to P5 | build now; training after G-1, G-2 |
| **Ready, use only if selected** | | |
| [R-2](configs/1v5r_release/R-2_labels_sensors_cannot_see.md) | P1 | C4 selects it; G-6 P5 merged |
| [R-3](configs/1v5r_release/R-3_radar_dropout_path.md) | P1, P2, P3 | C5 and C4 select it; P2 needs G-6 P5 |
| [R-6](configs/1v5r_release/R-6_duplicates_wrong_class.md) | what-if | C4 selects it |
| [SS-10](topics/designs/SS-10_ignore_aware_matching.md) | P1, P2 | the night's config has the filter on; P2 after Claude's step 4 |
| [SS-3](topics/designs/SS-3_facts_for_predicted_boxes.md) | P1 to P5 | `nothing_near` is a top row; P3 to P5 after Claude's step 2 |
| **No prompt yet, waits for** | | |
| [SS-4](topics/designs/SS-4_error_budget_table.md) |  | nothing: `budget` is in since v5.349; step 6 (GUI) after the first real table |
| [R-7](configs/1v5r_release/R-7_dense_labels_from_gt.md) |  | teacher gate L3 (G-2, G-9), R-1, R-2 |
| [R-10](configs/1v5r_release/R-10_frame_rate_sensitivity.md) |  | owner: question 1, labelled recordings at the vehicle rate |
| [R-11](configs/1v5r_release/R-11_ring_denoising.md) |  | C4 (surplus of false boxes at 1 to 5 m); G-6 P1, P2 |
| [R-12](configs/1v5r_release/R-12_camera_proposal_queries.md) |  | C4 |
| [R-13](configs/1v5r_release/R-13_doppler_direction.md) |  | C4 and gate R0 (question 2) |
| [G-2](configs/gt_lidar_camera/G-2_manual_labels_score.md) |  | GT checkpoint, T5, fact 6 of G-1 |
| [G-4](configs/gt_lidar_camera/G-4_views_and_checkpoints.md) |  | G-2 |
| [G-5](configs/gt_lidar_camera/G-5_lidar_sweeps.md) |  | facts 1, 4, 5 of G-1; G-2 |
| [G-7](configs/gt_lidar_camera/G-7_reference_refinement.md) | arm 1 = R-4 | arm 2: G-2 |
| [G-8](configs/gt_lidar_camera/G-8_lidar_time_of_moving_objects.md) | replaced by FP-10 |  |
| [G-10](configs/gt_lidar_camera/G-10_learned_track_refiner.md) |  | G-3 measured; owner's count of manual tracks |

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

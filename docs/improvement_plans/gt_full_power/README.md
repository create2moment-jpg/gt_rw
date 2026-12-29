# GT at full power

How far can the ground truth go if nothing has to stay: new architecture, several models, all sensors, whole recording? The order across all GT plans, with the training rules: [GT_ROUTE.md](../GT_ROUTE.md). Own thread beside [the existing GT plans](../configs/gt_lidar_camera/README.md), which improve today's model.
Status 2026-12-29: **designed and reviewed, nothing trained, no gain measured.**

| Page | Content |
|---|---|
| [DESIGN.md](DESIGN.md) | **Start here.** Limits, the two systems (SAFE and BOLD), roadmap, work packages (FP-23 was added later, only as a prompt page) |
| [REVIEW.md](REVIEW.md) | independent review of the first version; all findings accepted. Section and work package numbers there refer to that first version |
| [BRIEF.md](BRIEF.md) | goal, freedom, rules, data facts from the owner |
| [studies/](studies/) | A our data and code, B architectures and pipelines, C pretrained models, radar, use of labels |

## Prompts, in this order
| # | Prompt | Needs | Decides |
|---|---|---|---|
| 1 | [FP-03 lidar clock](prompts/FP-03_lidar_clock.md) | data only; **finished, also in Run Control** ([dataset checks](../../dataset_checks/README.md)) | whether wrong point times are a lever, also for today's model |
| 2 | [FP-01 facts](prompts/FP-01_facts.md) P1, P2 | data; source tables for P2 | test separation, checkpoint, rebuild |
| 3 | [FP-04 pose and counts](prompts/FP-04_pose_and_counts.md) | FP-03 done | the far-range ruler |
| - | [FP-10 point time](prompts/FP-10_point_time.md) P1 to P3 | build now; train after FP-03 | first training candidate for today's model |
| - | [FP-23 cleaner training data](prompts/FP-23_cleaner_training_data.md) P1 to P3 | filter now; list after DC-4 | whether fewer but better sequences train a better model |
| 4 | [FP-05 label team](prompts/FP-05_label_team.md) | owner sends it | the human limit |

No prompt yet on purpose: FP-02 (tables), the ladder of FP-08 and linking of FP-09 are written by Claude; everything else waits for a result named in DESIGN.md section 7.

**Rules of this thread:** about 1000 manual test sequences as one set, read once per finalist. Radar is one more optional sensor. "Beyond the state of the art" is said only after a measurement.

# DC-4: which labels contradict themselves?

State: **ready to run.** Best after [FP-04](../improvement_plans/gt_full_power/prompts/FP-04_pose_and_counts.md): a wrong pose moves all labels of a frame and looks like a label fault. Check: `tools/dataset_checks/label_quality.py` (name `label_quality`)

## In short
A real object keeps its size, does not jump and does not turn around within half a second. Labels that break this are wrong in at least one frame, and no model is needed to find them. The model learns from them, and they limit every score. The check counts such labels by class and distance, for manual and automatic labels apart, and lists the worst recordings so that they can be looked at.

## Evidence so far
None. How common this is in our data is unknown.

## How it is measured
Rules on one track over time, limits from physics and not from the data. A rule that fires is a **suspicion**, not a proven error: 30 cases per rule are looked at in the player before anything is filtered.

*Not measurable here:* a box that is wrong in the same way in all frames (wrong size from the start, constant offset), and objects nobody labelled. For those see labelling twice in [FP-05](../improvement_plans/gt_full_power/prompts/FP-05_label_team.md).

## Prediction and meaning (written before the run)
Prediction: automatic labels break rules more often than manual ones, mostly beyond 100 m; manual labels mostly keep one size per track.

| Outcome | Meaning | What we do |
|---|---|---|
| a rule fires on many labels and most looked-at cases are errors | the label source has a systematic fault | faults pile up in some recordings: leave those out of the training ([FP-23](../improvement_plans/gt_full_power/prompts/FP-23_cleaner_training_data.md)). Spread evenly: set the **boxes** to ignore. Either way one training with and without; report the fault to the label team |
| fires often, looked-at cases are fine | the rule is wrong | correct the rule, new VERSION |
| fires rarely | labels are consistent | close; label errors are not the main limit of this kind |
| automatic far worse than manual | the automatic labels limit the model | track clean-up first ([G-3](../improvement_plans/configs/gt_lidar_camera/G-3_offline_tracking.md)), label confidence ([G-9](../improvement_plans/configs/gt_lidar_camera/G-9_label_confidence.md)) |

## What was built
The rules of the page [GT quality](../../features/gt_quality.md), from the same code (`sensor_state.metrics.label_rules`): jump, turn-around, class, length, hole, broken track, double box, and apart from them faults of a whole frame and missing frames. Counted by distance, manual and automatic labels apart. `worst.csv` beside the report names the recordings with the most suspicions per label; the report itself has no names.

Left out: labels without lidar points (in [DC-5](DC-5_basic_counts.md)); labelled speed against the speed of the track, because the axes of the labelled speed are not verified.

## Result
| Date | Version | Data | Numbers | Decision |
|---|---|---|---|---|
| | | | | |

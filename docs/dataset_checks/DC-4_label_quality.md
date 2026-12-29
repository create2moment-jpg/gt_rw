# DC-4: which labels contradict themselves?

State: **prompt ready, not built.** Run it after [FP-04](../improvement_plans/gt_full_power/prompts/FP-04_pose_and_counts.md): a wrong pose moves all labels of a frame and looks like a label fault. Check: `tools/dataset_checks/label_quality.py` (to be written)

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

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL: Write a new dataset check that counts labels which contradict themselves over time. Read only, no model.

READ FIRST: docs/dataset_checks/README.md; this page; tools/dataset_checks/lidar_clock.py (copy its structure: TITLE, VERSION, measure, summary,
lines, verdict) and run.py; modules/sensor_state/src/sensor_state/core/model.py (LabelBox, EgoState, FrameInfo).

FACTS: LabelBox: center (m, car frame, x forward, y left, z up), size (length, width, height in m), yaw_rad, velocity (vx, vy in m/s or None; None for all manual labels of the local sample),
label_class, track_id, kind ("object" or "ignore"). EgoState.rotation (3x3) and .translation (3) take the car frame to the world.
Frames are about 0.47 s apart. Work on kind "object" with a track_id. Compare only frames that follow each other (gap below 0.6 s).

TASK: tools/dataset_checks/label_quality.py. measure() returns per rule, class and distance band (0-50, 50-100, 100-150, 150-250 m): [checked, fired].
R1 size: length differs from the track's median length by more than 0.5 m and 10 %.
R2 jump: the world position differs from the straight line between the frame before and after by more than 0.5 x 10 m/s^2 x dt^2
   (dt = half the time between those two; about 1.1 m).
R3 turn-around: yaw changes by more than 120 degrees between two frames.
R4 class: the class differs from the class most frames of the track have.
R5 speed (only labels that have a velocity; report the share without one): labelled velocity in the world and the velocity from the positions of the frame before and after differ by more than 3 m/s.
   CHECK FIRST in the reader whether velocity is relative to the car or to the ground, and in which axes; report the evidence.
R6 double: two boxes of one frame with centres closer than 0.5 m (count each pair once).
R7 empty: a box within 50 m, not occluded as far as the label says, with 0 lidar points inside; in 3 frames per recording only (reading points is slow).
Frame fault: when R2 or R5 fires for at least half of the tracks of a frame (and at least 3), count one "frame fault" and none of the single ones:
   then the pose or the time of the frame is wrong, not the labels.
Also per sequence (FP-23 needs them): tracks per class, share of moving tracks, share of tracks with exactly one size.
Labels that are in a frame twice, exactly alike, are removed by the reader before R6 sees them: report its count LABEL_TWICE (reader.data_issues).
summary(): manual and automatic apart; share fired per rule, class and band; bands with fewer than 200 checked labels say "too few".
run.py: new option --find <id>: prints the recording key of an id from results.jsonl on the screen only, so the owner can open it in the player.
summary() never sees an id. So the list of the worst comes from a second new option of run.py, --worst <rule> <n>: reads results.jsonl, prints the n ids
with the highest share fired (at least 50 checked).
Add the name to DCHECK_NAME in integrations/gtwb_integ_ref/launch_commands.py.

TESTS TO WRITE FIRST (made-up tracks): a perfect track with constant speed and one with 4 m/s^2 braking -> no rule fires; one frame moved by 2 m ->
R2 fires for this frame only (its neighbours are 1.0 m off, the limit is 1.09 m); moved by 3 m -> also for its two neighbours; all 5 tracks of a frame
moved by 2 m -> one frame fault, R2 never; length 4.5, 4.5, 6.0, 4.5 -> R1 once; yaw 0, 180, 0 degrees -> R3 twice; yaw 179 -> -179 -> R3 never;
class car, car, truck, car -> R4 once; missing frame in between -> R2 and R5 not checked there; two boxes 0.2 m apart -> R6 once.

ACCEPTANCE: tests pass; a try with 5 recordings runs; the table is printed; no recording names in report.json.
DO NOT: delete or change labels; tune a limit until the numbers look good; use the test split; call a fired rule an "error".
STOP AND ASK WHEN: the axes of the velocity stay unclear; a rule fires on more than 30 % of the manual labels (the rule or the reader is wrong).
```

## Result
| Date | Version | Data | Numbers | Decision |
|---|---|---|---|---|
| | | | | |

# DC-5: what does training lose or misread, counted?

State: **ready to run.** Check: `tools/dataset_checks/basic_counts.py` (Run Control > "Check the dataset" > *Counts*)

## In short
The loader drops or changes some labels without a word. This check replays its rules on the labels and counts how often it happens. It also counts gaps in time, rare classes, labels without lidar points, and useless lidar points. It also counts labels without a speed, and how far the lidar scan is from the frame time. One run answers concerns D3, D4, D6, D9, D12, D13 and D17 to D19 of the [concern list](../improvement_plans/CONCERNS.md).

![Three frames as bars with 250 places; in the fuller ones ignore regions and then objects are lost](../figures/crowded_frames.svg)

*The list of a frame as a bar with 250 places. Green are objects, amber are ignore regions, red is lost.*

## Evidence so far
- **[read in code]** At most 250 boxes per frame are kept (`MAX_BOX_COUNT`, `SD/definitions.py:30`; `xtorch_common/.../common/bev_box3d_loader.py`, `add_box`). Objects are added first, ignore regions last, the rest is dropped silently. A dropped object is background for the training.
- **[read in code]** An object with a class the model does not have is left out as well; its area is only marked in a mask that this training does not read (finding F-121).
- **[sample, 2 recordings]** nothing lost at the limit, at most 18 boxes in a frame, no gap. **None of the 105 manual labels has a velocity, all automatic ones have it** (checked in the stored files). In one recording 35 % of the lidar points lie close to the sensor, in the other 0.2 %. Two recordings say nothing about the data set.

## How it is measured
**Settings:** the defaults (split TRAIN, both kinds of labels, dataset version empty = 13, which the training reads); 1000 recordings of each kind first.

Labels in all frames, lidar points in 3 frames per recording. A box counts when its centre is inside the grid of the model (x -96 to 192 m, y -48 to 48 m).
*Limits:* "no points" is counted in a box made 0.2 m wider. Points of fast objects can lie outside it ([DC-1](DC-1_lidar_point_time.md)), so the number is an upper bound for moving objects. A label without lidar points can still be visible for a camera. Points close to the sensor are "no return" points or our own car. Labels that are in a frame twice, exactly alike, are counted once here, while the loader gives both a place.

## Prediction and meaning (written before the run)
Prediction: the limit is reached in few recordings (parking, traffic jams), more often with automatic labels. Labels without points become common beyond 100 m.

| Outcome | Meaning | What we do |
|---|---|---|
| objects or ignore regions are lost | training teaches "nothing there" for real objects | surplus boxes become ignore instead of nothing, or a higher limit: one small change set, prompt after the count |
| unknown classes occur | the same for these objects | turn them into ignore boxes, same change set |
| manual labels have no velocity | they teach no speed, and speed errors cannot be read from them | compute speed from the track, evaluation first (concern D17) |
| objects or ignore regions dropped at the edge of the grid | a detection there counts as wrong | keep them as ignore, same change set |
| scans above 460,800 points | one sector of the scan is missing | remove useless points before the cut |
| the lidar sample is often more than 10 ms from the frame time | positions shift with our own speed, unless corrected | check the correction first (concern D19) |
| many labels without points | the model must guess, or learns to invent boxes | by band: set to ignore or lower weight, after looking at 30 cases |
| a class has very few objects, or none far away | the score of this class rests on little | draw such sequences more often, or ask for more manual labels |
| many odd frame steps | speed and tracks are wrong there, the tracker counts frames | filter these sequences with [FP-23](../improvement_plans/gt_full_power/prompts/FP-23_cleaner_training_data.md) |
| many points close to the sensor | one cell of the lidar grid is flooded; effect unknown | remove them before the network, one training |
| nothing | these doubts are closed | write it into the concern list |

## Result
| Date | Version | Data | Numbers | Decision |
|---|---|---|---|---|

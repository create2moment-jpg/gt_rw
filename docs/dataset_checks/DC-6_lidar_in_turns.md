# DC-6: do lidar points fit parked cars while we turn?

State: **ready to run**. Check: `tools/dataset_checks/lidar_turn.py` (name `lidar_turn`)

## In short
In a turn everything around us moves sideways, more with distance: at 40 degrees per second, 50 ms are 0.9 m at 25 m. If lidar, labels and our own position are not from the same moment, parked cars show it. A model trained on that learns boxes beside the points, or is counted wrong although it is right.

## Evidence so far
One sequence of the test data, seen by the owner on 2027-01-01: in a sharp turn the points of parked cars lay inside the boxes of the model and beside the labels, and fitted again after the turn. Cause open. The local sample has no turn, so it only shows that the check reads the files and finds the cars.

## How it is measured
Parked vehicles from 5 to 50 m (parked: they keep their place in the world in frames without turning), up to 9 turning and 3 calm frames per recording.

1. **Points against labels:** by which angle around our car must the points turn to lie in the box? Against our turn rate this is a line; its slope is the time.
2. **Labels against our position:** the direction of the label against the usual place of the same car.

A car is left out when its points show less than 70 % of its visible width, when the best angle is not sharp, or when another label could lend it points. Our own driving and a constant offset are fitted beside the time.

*Not measurable:* an error that labels and points share (labels drawn on the same points). Labels placed once in the world with this same position always fit it; the answer then says so. A late position looks like early labels.

## Prediction and meaning (written before the run)
Prediction: automatic labels were made from the lidar, so points and labels fit. Manual labels may be off in turns. 20 recordings with turns are needed for each kind; 5 recordings (*Try*) always say "too few".

| Outcome | Meaning | What we do |
|---|---|---|
| points off, labels fit our position | the lidar time is wrong | correct the points to the frame time, in training and in the evaluation |
| points off, labels off by the same | the labels are late | label team; shift the time of the labels |
| only in some recordings | some drives have a fault | leave those out ([FP-23](../improvement_plans/gt_full_power/prompts/FP-23_cleaner_training_data.md)) |
| no time error | not the data | look at the model: Scorecard, *Error while we turn* |

If "points at their own stamp" is near 0 while the first number is not, the time stands in the file and only has to be used.

## Result
| Date | Version | Data | Numbers | Decision |
|---|---|---|---|---|
| | | | | |

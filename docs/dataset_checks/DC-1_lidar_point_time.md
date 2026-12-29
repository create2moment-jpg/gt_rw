# DC-1: do lidar points and labels of moving objects belong to the same moment?

State: **ready to run**. Check: `tools/dataset_checks/lidar_clock.py` (name `lidar_clock`). Used by the GT design, [section 3.2](../improvement_plans/gt_full_power/DESIGN.md).

## In short
A lidar scan takes about 0.1 s, but the file stores one time for all points. Our own motion is corrected, the motion of others is not: a moving car is stored where the beam hit it. Key frames are 466.7 ms apart, which is not a whole number of turns, so the scan start also moves from frame to frame. The model sees points and label shifted against each other by an amount that changes and that no input tells it. This can cost position and speed accuracy, most for fast objects.

![The lidar points of a moving car lie ahead of or behind its label, by another amount in every frame](../figures/lidar_point_time.svg)

*The same car in three key frames. Green is the label, blue are the lidar points. The label stays with the car, the points jump, because the turn of the lidar starts at another time in every frame.*

## Evidence so far (local sample, one measurable recording: a mechanism, not a result)
- The scan start jumps by 33.8 ms (median). Points of moving cars follow the firing time by 0.84, labels by 0.00. A second, separate implementation gave the same picture.
- Not known: how common it is, whether all vehicles and data versions have it, whether it costs the model anything.

## How it is measured
1. **Clock:** "no return" points lie at the sensor origin, shifted by the correction for our own motion. Their place shows the time of every part of the scan.
2. **Follow factor:** for labelled moving objects, how far points and labels follow that time (0 = not at all, 1 = fully), with an interval over recordings.
3. **Impact:** `speed x time` per box: the offset, and its change from one frame to the next, by speed and distance. This is calculated, so it counts only as far as the points factor is near 1. A detector can learn a constant offset; the **change** is the part it cannot know.

*Not measurable* (counted with the reason, never read as "no error"): our car stands or is slow, or the file has no "no return" points. In the sample one of two recordings had none. If this share is large, look at which recordings are left before drawing conclusions.

## Prediction and meaning (written before the run)
Prediction: points above 0.5, manual labels below 0.5.

| Verdict | Meaning | What we do |
|---|---|---|
| TIME ERROR CONFIRMED | points and labels are from different moments | look at the table: which share of the moving boxes changes by more than 0.5 m between frames? Then the error table step "perfect time" (FP-08) shows what the model could gain, and only then one training with the point time as input (FP-10) |
| NO TIME ERROR IN THE POINTS | moving objects are already corrected | close this lever |
| LABELS FOLLOW THE POINTS | both are from the firing time | the labels are late against camera and radar: a question for the label team |
| NOT CLEAR, TOO FEW | not enough measurable recordings | report the "not measurable" reasons; Claude adds a second way to find the clock |

Manual and automatic labels are reported apart: automatic labels come from a model that saw the shifted points, so they may follow them. If they do and the manual ones do not, the two label kinds teach different positions.

## Run it
See [README](README.md). First *Try*, then *Run* with **both** kinds of labels (default), 1000 recordings of each. Both are needed: [FP-10](../improvement_plans/gt_full_power/prompts/FP-10_point_time.md) may only be trained when both verdicts are known. Leave the dataset version empty (13, as the training). On the small PC one recording took about 5 s per process; the try prints the estimate for your machine.

## Result
| Date | Version | Data | Numbers | Decision |
|---|---|---|---|---|
| | | | | |

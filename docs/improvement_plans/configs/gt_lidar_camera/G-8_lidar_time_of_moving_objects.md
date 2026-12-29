# G-8 Lidar time of moving objects: a fact first

Status and result: [README.md](README.md) of this folder. Class: label and ruler quality; S to settle the fact, M to fix; certainty low. **New plan of 2026-12-28 (verdict).** Related: F-157, F-58, F-93.

**Replaced on 2026-12-29 by [FP-10](../../gt_full_power/prompts/FP-10_point_time.md).** The time of each point can be recovered from the stored scan even though the file holds one time per scan ([DC-1](../../../dataset_checks/DC-1_lidar_point_time.md)), so "stop if there is no per-point time" no longer holds.

## Plan
- **Problem and mechanism.** A lidar turn takes time; the points of a moving object are captured at different moments. The loader is said to discard per-point time (F-157, documentation; not re-read in code). A box fitted to such points is shifted along the direction of travel. If manual labels are drawn on the same cloud, labels, model and ruler shift together.
- **Evidence.** [read in a paper by the study] mean lengthwise error 1.36 m and 2.54 m on two data sets, growing with speed ([box error study](https://arxiv.org/abs/2601.14038), 30 sequences, preprint). Our own figure (F-157, up to +-1.5 m at 30 m/s) is an estimate. Thin.
- **The study's kill test does not work.** "No speed trend against manual labels = no problem" is wrong when the manual labels share the shift: the trend is then flat although the error exists. A valid test needs a reference that does not come from the same cloud.
- **Valid checks, in order.** (1) Fact 4 of G-1: is per-point time in the raw data? If not, stop here; nothing can be corrected. (2) With per-point time: for fast vehicles, fit the box once to the points as they are and once to points moved to one common time with the label's velocity; the difference along the vehicle, against speed, is the size of the error. No training. (3) Independent witness: radar range of the same object at the radar's own time stamp.
- **Change (only after 2 shows a material shift):** keep point time in the loader and compensate in the label fit; for the release model the label must hold the position at the camera / radar time.
- **Effect on 1v5r:** direct: a label shift is regression noise at the 1 m ruler for fast objects. **Export:** none.

## Prediction (write before the test)
Check 2: the shift grows with speed, not with range, and is below the 1 m ruler for most objects in town and near it on motorways. A guess.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: fact 4 of G-1 (card C1): is a per-point time in the raw lidar files? No: this plan ends. Yes: the prompt for check 2 follows.

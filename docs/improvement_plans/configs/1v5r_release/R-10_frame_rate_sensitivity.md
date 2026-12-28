# R-10 Frame-rate sensitivity: one check, then frame skipping

Status and result: [README.md](README.md) of this folder. Class: field behaviour, not a lever on a 2 Hz score; S to check if the data exist; certainty open. **New plan of 2026-12-28 (verdict).** Related: OPP-33, OPP-18, W37, point 8 of the brainstorm.

## Plan
- **Problem and mechanism (code).** Training data are 2 Hz (`SDT/model.py:191`). The memory is moved with the real time step, but the network is never told the step, and the track rule counts misses in frames (`tracker_miss_tolerance=4`, `TC/:423`), so its time changes with the rate.
- **Evidence.** [read in a paper by the study] a BEV camera model fell from .415 to .341 mAP when run at 12 Hz with a short gap ([ASAP](https://arxiv.org/html/2212.08914)); StreamPETR reports only a slight loss for another interval. Camera-only, they disagree. [H] for our model.
- **Change, only after the check.** Training with varied frame gaps (random skip of one frame); time-step conditioning of the memory only together with varied gaps (with a constant step it has nothing to learn).
- **Cheapest test (no training).** The same checkpoint on the same recordings at 2 Hz and at the vehicle rate, scored on the same labelled time stamps. Needs labelled recordings at full rate: **owner question 1 and question 2 of the function review.** A weaker stand-in that needs no new data: every second frame (1 Hz); it shows sensitivity to the step, not the behaviour at the vehicle rate.
- **Effect on GT:** the same question (training 0.467 s, production said to be 15 Hz): G-1.
- **Export:** none for skipping; a few linear layers for conditioning.

## Prediction (write before the test)
At the vehicle rate: position scores equal within the interval, velocity error and the number of short-lived tracks worse. Written as a guess; the two papers disagree.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: owner question 1 in [README](../../README.md) (frame rate of the release model) and the answer whether labelled recordings at the vehicle rate exist. Prompt follows then.

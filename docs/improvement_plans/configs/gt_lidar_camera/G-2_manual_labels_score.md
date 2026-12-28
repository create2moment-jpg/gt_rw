# G-2 The whole chain on manual labels, with ignore regions honoured

Status and result: [README.md](README.md) of this folder. Class: evaluation; S; certainty high. **Full replacement of 2026-12-28 (verdict): from one checkpoint to the chain.**

## Plan
- **Mechanism.** Most training and test labels are auto labels; agreement with them measures similarity to the previous labeller. The label a customer of the GT model gets is not the model output but the output of the chain behind it (tracker, merge, filters). Where quality is made or lost is unknown.
- **Experiment.** Same clips, manual labels only, three outputs: **raw model / after the tracker / final label.** Each as manual x ignore filter on / off. Split by class, range, object speed, lidar points in the label box.
- **Three cautions (from the study, accepted).** (1) About half of the manual sets overlap training data (documentation, not checked): report the overlap and the non-overlap apart. (2) Manual labels may carry the same time error for fast objects as the model (G-8): the speed split shows a trend only if they do not. (3) Without a second human label of the same clips nobody knows the ceiling: ask the owner for a small set labelled twice; the difference between two people is the best score that means anything.
- **Decides:** if misses dominate, G-7 and G-5 move up; if box error dominates, G-3 and G-8; if the tracker already recovers most, G-3 shrinks to size and smoothing.
- **Workbench:** `label_kind` exists on recordings (`SS/core/model.py:35`). Needs T5 (label stream) and a GT checkpoint.
- **No training. No export.**

## Prediction (write before the test)
The manual-label number is lower than the auto-label number and the ranking of error causes differs. The final label is better than the raw model in recall and worse or equal in centre error (a tracker adds objects, it does not move boxes). The non-overlap part is worse than the overlap part.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: (1) a trained GT checkpoint on the target (owner question 4), (2) T5 (the label stream), (3) fact 6 of G-1: which outputs of the chain can be stored. Prompt follows then.

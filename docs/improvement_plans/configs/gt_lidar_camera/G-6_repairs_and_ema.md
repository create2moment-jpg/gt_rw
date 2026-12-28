# G-6 One correctness + EMA retrain for GT

Status and result: [README.md](README.md) of this folder. Class: training; M.

## Plan
F-49, F-23, F-21, F-85 with a GT-specific ignore tolerance, plus EMA as a second checkpoint of the same run. Expect little from the scale fixes
(uncertainty weighting absorbs constants, DD04-C2); the structural ones and the ignore tolerance are the content.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **EMA** is the callback of R-5 (same code, `training_config.weight_ema_decay`); raw and EMA weights of the same run are compared.
- **Not added: augmentation.** The study asks for flips and rotations in this run. Rejected for now: it would be a second change in one training; a sequence-consistent flip must mirror five images, calibration, ego motion, velocity, yaw rate and labels together; and the existing transform is commented out in the release configs (`MM/configs/model/release_temporal/model.py:556`), reason unknown (owner question). It gets its own plan when the train / validation gap on manual labels shows over-fitting.
- **Not added: rare-class sampling.** Own change, own run, after the class split of G-2.
- **Finish on manual labels:** the fine-tune stage exists (3 x 100k frames, `GT/model.py:611-707`). Evaluate the checkpoint before and after that stage in G-2 before inventing a new loss for label noise.

### Prompt for Copilot (Terra)
EMA: the prompt of R-5. Repairs: prompt follows after G-1 (each repair is one change set with its own off switch).

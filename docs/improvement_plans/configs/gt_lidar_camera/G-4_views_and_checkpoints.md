# G-4 Test-time augmentation and checkpoint ensemble

Status and result: [README.md](README.md) of this folder. Class: inference-only; S; certainty medium.

## Plan
- **Flips and rotations at test time are out.** The published gains come from models trained with the same flips ([3DAL](https://arxiv.org/abs/2103.05073) +3.39 AP, read in a paper by the study). This model is trained without any geometric augmentation (`train_transforms=[]`), so a mirrored scene is new to it.
- **What stays: an ensemble of the epoch checkpoints.** They exist for free: one per epoch is saved (`MM/configs/run.py:626-636`). [read in a paper by the study] three models merged +2.17 mAP, and some pairs gave nothing ([AFDet](https://arxiv.org/abs/2006.15505)). [H] for neighbours of one run: less than for different models.
- **Rule:** merge boxes of one frame before tracking; a tracker per member gives conflicting ids.
- **Cheapest test (no training):** last two epoch checkpoints, manual subset, weighted box fusion per frame, no tracking: recall and centre error against the last checkpoint alone.
- **Prediction:** recall of far objects rises a little, centre error does not change; if EMA (R-5 / G-6) is on, the ensemble adds nothing to it.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: G-2 (the manual-label subset and a GT checkpoint; two epoch checkpoints of one training must exist). Prompt follows then.

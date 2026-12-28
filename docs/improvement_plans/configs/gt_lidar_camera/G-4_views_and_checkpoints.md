# G-4 Test-time augmentation and checkpoint ensemble

Status and result: [README.md](README.md) of this folder. Class: inference-only; S; certainty medium.

## Plan
Mirror and small yaw rotations of points and images, fused by weighted box fusion. Free for an offline labeller. Kill: one flip, manual subset.
Careful with the deformed-cylinder cameras: a mirrored image needs mirrored calibration; do lidar-only TTA first.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

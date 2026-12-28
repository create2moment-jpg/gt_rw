# G-1 Two runtime checks

Status and result: [README.md](README.md) of this folder. Class: definite-bug candidates; minutes; decisive.

## Plan
F-58 (lidar `delta_t` NaN drops points) and F-94 (camera init `None` unless an AzureML variable is set). Both are still "Hypothesis" in the register.
If either holds, every GT number so far describes a crippled model. **Kill experiment = the check itself** (`gtdebug_capture.check_lidar_nan`;
print `weight_init_*` from the composed config of a real job). Prediction: "F-58 is benign" (the register's own counter-evidence DD01-C1). No retrain to check.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

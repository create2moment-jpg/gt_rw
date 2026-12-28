# G-1 Six runtime facts

Status and result: [README.md](README.md) of this folder. Class: facts; minutes to an hour; decisive. **Full replacement of 2026-12-28 (verdict): three facts became six.**

## Plan
Each fact is a yes / no with the evidence line. No fix, no training.
1. **F-58:** does the lidar `delta_t` contain NaN, so that points are dropped (`gtdebug_capture.check_lidar_nan`)?
2. **F-94:** did the last real GT training load camera start weights (`weight_init_*` of the composed config of a real job; the value depends on an environment variable read at import, `MM/configs/train.py:66-93`)?
3. **Frame spacing in training** (F-99: about 0.467 s) and **in label production** (documentation: 15 Hz). If they differ by a factor of about 7, the memory and the "4 misses" rule (`TC/:423`) run far from their training condition.
4. **Is per-point lidar time still in the raw data,** or lost before the loader (F-157)? It decides whether G-8 is possible at all.
5. **Does the GT model have to export to ONNX for label production?** The config says so (`GT/model.py:220`, `:435-443`). It limits every model change (G-5, G-7).
6. **Is the backward + forward tracker behind the model switched on for the current label version,** and which stages follow it? Known from documentation only. It decides the content of G-3.
- **Why first:** if 1 or 2 holds, every GT number so far describes a crippled model; 3 to 6 decide which GT plans are possible.
- **Cheapest test = the check itself.** Card C1, which also holds facts 4 to 6.

## Prediction (write before the test)
F-58 is benign (the register's own counter-evidence DD01-C1). Fact 3: the rates differ. Facts 4 and 6: unknown, no prediction.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
No own prompt. Card [C1](../../cards/C1_gt_runtime_checks.md) holds both: P1 = facts 1 to 4, P2 = facts 5 and 6.

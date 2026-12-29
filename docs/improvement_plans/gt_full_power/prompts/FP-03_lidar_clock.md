# FP-03: when was each lidar point taken, and do the labels follow?

Status: **built and tested; run it first.** It is now a dataset check: reason, meaning of each outcome and place for the result are in [DC-1](../../../dataset_checks/DC-1_lidar_point_time.md). Easiest start: Run Control > "Check the dataset".

**If confirmed:** the time fix becomes a lever for today's GT model (FP-10). **If the points factor is near 0:** this lever is closed.

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL: Run one finished, read-only check over the full dataset and report its result. Do not change code.

READ FIRST: docs/dataset_checks/README.md and docs/dataset_checks/DC-1_lidar_point_time.md.

TASK:
1. python -m pytest -q tests/dataset_checks
2. Try: DCHECK_DATA="<dataset root>" DCHECK_OUT="<report folder outside the dataset>" sh commands/66_dataset_check.sh
   Report the time estimate in its last line.
3. Full run, so that it survives a lost connection: start it from Run Control, or with
   nohup env DCHECK_MODE=run DCHECK_DATA="<dataset root>" DCHECK_OUT="<report folder>" sh commands/66_dataset_check.sh > dataset_check.log 2>&1 &
   If it stops, start the same command again; it continues.
4. Report the table and the RESULT line unchanged, and give report.json to the owner.

ACCEPTANCE: tests pass; the verdict does not start with PARTIAL, or you say why recordings are missing.

DO NOT: change limits in the check to get another verdict; paste recording ids, places or paths.

STOP AND ASK WHEN: more than 1 in 10 recordings fail to read; the clock is measured in fewer than 1 in 10 recordings; a test fails.
```

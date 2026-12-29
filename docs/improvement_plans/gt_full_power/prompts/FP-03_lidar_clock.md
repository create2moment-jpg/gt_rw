# FP-03: when was each lidar point taken, and do the labels follow?

Status: **tool built and tested; run it first** (`tools/gt_full_power/lidar_clock.py`, tests `tests/night/test_lidar_clock.py`). Design: [../DESIGN.md](../DESIGN.md) section 3.2. No GPU, no checkpoint, no detector.

**What the local sample shows** (one measurable recording, so a mechanism and not a result): the scan start jumps by about 34 ms from frame to frame; points of moving cars follow the firing time (factor 0.84), the labels do not (0.00). A second, separate implementation gave the same picture.

**Prediction, written before the run:** points above 0.5, labels below 0.5. **If it is confirmed:** the time fix becomes a lever for today's GT model (FP-10). **If the points are near 0:** moving objects are already corrected in the data set and this lever is closed.

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL: Run one finished, read-only check on the target machine and report its result. Do not change code.

READ FIRST: the text at the top of tools/gt_full_power/lidar_clock.py.

FACTS: A lidar scan takes about 100 ms. The stored file has one time for the whole scan. The tool finds the real time of the points from
"no return" points at the sensor origin and checks for labelled moving objects whether points and labels follow that time.
It reads the data set like the scene facts do (same --data value as in commands/64_scene_facts.sh). It writes one JSON file.

TASK:
1. In the workspace folder run the tests:
   python -m pytest -q tests/night/test_lidar_clock.py
2. Run with 5 recordings to see that it reads the data:
   python tools/gt_full_power/lidar_clock.py --data "<dataset root>" --split train --labels manual --max-recordings 5 --out clock_5.json
3. If "failed_to_read" is empty, run 100 recordings in the background so that it survives a lost connection:
   nohup python tools/gt_full_power/lidar_clock.py --data "<dataset root>" --split train --labels manual --max-recordings 100 --out clock_100.json > clock_100.log 2>&1 &
4. Report the whole "summary" block of clock_100.json, unchanged.

ACCEPTANCE: 7 tests pass; "summary" has a verdict; you report how many recordings were not measurable and why.

DO NOT: use the test split; change limits at the top of the tool to get another verdict; paste recording ids, places or paths.

STOP AND ASK WHEN: the data set is not found; more than 1 in 10 recordings fail to read; the clock is measured in fewer than 10 recordings
(then report "not_measurable" and stop, Claude will add another method); a test fails.
```

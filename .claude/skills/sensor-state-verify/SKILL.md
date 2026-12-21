---
name: sensor-state-verify
description: Run every check of the sensor_state module and its plug-in packages and report exact commands and results - tests, ruff, architecture and import rules, copy test, supplier scan, privacy, real-sample check when available. Use before every commit and at the end of every card.
---
# Verify sensor_state

Run from the repository root with the repository's Python environment (Python 3.12 or newer; numpy, pyarrow, duckdb, pytest). Add `-p no:cacheprovider`.

| Check | Command | Must be |
|---|---|---|
| core tests | `python -m pytest -q modules/sensor_state/tests` | all pass |
| plug-in tests | `python -m pytest -q modules/sensor_state_loomy/tests` | all pass |
| real sample | same, with `SENSOR_STATE_LOOMY_SAMPLE` set to a local Loomy test split (never commit its path) | all pass, numbers unchanged unless the card says why |
| lint | `ruff check modules/sensor_state modules/sensor_state_loomy` | clean |
| architecture, imports, supplier names, privacy, copy test | part of the test suites | pass, none skipped without a reason |
| gt_rw guards | `python tools/dev/check.py` (gt_rw) when files outside `modules/` changed | green |

## Report
The exact commands, pass/fail counts, skipped tests and why, changed real-sample numbers (old -> new, reason). If something could not be run (no sample, no Linux), say so plainly.

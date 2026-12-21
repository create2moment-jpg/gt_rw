---
name: gtrw-verify
description: Run every check of gt_rw (and its modules) that a change needs and report exact commands and results - check.py, single suites, frontend runner, layers, supplier scan, integrity gate, sensor_state module suites. Use before every commit and at the end of every card.
---
# Verify a change

Commands for the target (Linux); on Windows use `.venv\Scripts\python.exe`. Full list: `AGENTS.md` §5 "Run and test".

| What changed | Run | Must be |
|---|---|---|
| anything | `uv run python tools/dev/check.py` (lint, types, every suite, frontend in a headless browser) | green |
| one backend area, while working | `python tests/backend/run_tests.py <file>` and the other `tests/*/run_tests.py` | green |
| frontend | `check.py --only-frontend` (or `--strict` when a browser must be found) | green |
| imports between packages | `tests/backend/test_layers.py` (part of check.py) | green, no new allowlist entry |
| supplier knowledge | `check.py --supplier-report`; `tests/backend/test_supplier_names.py` | no new hits in product folders |
| capture code (zone 1) | the bit-identity check (skill `gtrw-capture-change`) | identical |
| `modules/sensor_state*` | `python -m pytest -q -p no:cacheprovider modules/sensor_state/tests modules/sensor_state_loomy/tests`, `ruff check modules`; real-sample tests with `SENSOR_STATE_LOOMY_SAMPLE` set to a local test split (never committed) | green; changed numbers explained |
| commit | pre-commit hook: reference integrity, ruff, pyrefly ratchet | passes without new ignores |

## Report
Exact commands, pass/fail counts, every skip and why, what could not be run (no GPU, no browser, no sample) said plainly.

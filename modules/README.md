# Modules

Each folder here is a **self-contained module**: it runs, is tested and can be moved on its own. gt_rw is only its current home (owner decision 2026-12-21).
Later a module can become its own repository or part of another one by copying its folder.

| Module | Purpose | Status |
|---|---|---|
| `sensor_state` | facts about every labelled object, model results and questions about them | facts built (cards S0.1-S0.3); runs, matching and questions next (S2, S3); plug-in `sensor_state_loomy` reads Loomy; [requirements](../feature_development/sensor_state_evaluation_platform/MODULE_REQUIREMENTS.md), [interface](../feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md) |

## Rules
1. **No imports across the border.** A module imports nothing from gt_rw, another module or the reference project, and gt_rw imports nothing from a module.
2. **Connection only by files and command line**, as described in the module's interface. gt_rw shows a module through a plugin.
3. **Everything it needs is in its folder:** `pyproject.toml`, source, tests, README.
4. **The copy test:** its tests pass on a copy of the folder outside this repository.
5. No real data, personal data or machine paths in the folder.

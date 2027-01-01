# Modules

Each folder here is a **self-contained module**: it runs, is tested and can be moved on its own. gt_rw is only its current home (owner decision 2026-12-21).
Later a module can become its own repository or part of another one by copying its folder.

| Module | Purpose | Status |
|---|---|---|
| `sensor_state` | facts about every labelled object, model results and questions about them | facts built (cards S0.1-S0.3); runs, matching and questions next (S2, S3); plug-in `sensor_state_loomy` reads Loomy; [requirements](../feature_development/sensor_state_evaluation_platform/MODULE_REQUIREMENTS.md), [interface](../feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md) |
| `split_quality` | which splits of a dataset are good enough to train on, and what would be lost without the others; decided from stored measurements | version 1: records, policies, report, list; [README](split_quality/README.md), [plan](../docs/improvement_plans/topics/designs/DQ-1_split_quality_module.md) |

## Rules
1. **No imports across the border.** A module imports nothing from gt_rw, another module or the reference project, and gt_rw imports nothing from a module. A plug-in may import its core. The table `ALLOWED_LIBRARY_IMPORTS` in `tests/backend/test_layers.py` holds what is allowed.
2. **Connection only by files and command line**, as described in the module's interface. gt_rw shows a module through a plugin.
3. **Everything it needs is in its folder:** `pyproject.toml`, source, tests, README.
4. **The copy test:** its tests pass on a copy of the folder outside this repository.
5. No real data, personal data or machine paths in the folder.

## A new library
`split_quality` has the package shape of xflow, so moving it there means copying its folder. For the next library:
1. Name the step it makes better and who uses it. No user yet: no library.
2. Copy `split_quality`, rename the folder, `src/<package>` and `tests/<package>_tests`, and empty them.
3. `pyproject.toml`: change name, description and wheel path; keep the rest.
4. `src/<package>/_version.py`: start at `0.1.0`. The build of xflow reads the version with its own `hatch_build.py`; there is none here, so a wheel cannot be built in this repository yet. We use a library by its path.
5. `requirements.txt` holds other packages, `requirements_internal.txt` our own libraries. Empty files stay.
6. Everything public is exported by `__init__.py`; hosts use nothing else.
7. Every stored file names its schema and version; readers refuse a newer one.
8. Keep `test_package.py`: it proves the copy and the imports. The wheel is NOT PROVEN: there is no build hook and no Python 3.12 with the build tools here, so that test is skipped.
9. Add the package to `ALLOWED_LIBRARY_IMPORTS`, and its `src` to `search-path` in `pyrefly.toml`.
10. Add a row to the table above, a README and a CHANGELOG.

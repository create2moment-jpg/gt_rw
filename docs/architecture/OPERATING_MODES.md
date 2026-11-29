# Operating Modes

Reading the reference source and executing the reference model are different risks, so the platform separates them.

## Mode 1: Offline analysis (current, safest)
Static analysis of source, configs, existing outputs, checkpoint metadata and previously captured results. Nothing in the reference is executed or imported. All outputs go to the workspace.

## Mode 2: External model execution
The reference model runs in a separate subprocess launched from `adapters/`:
- working directory inside the workspace (`artifacts/runs/<run_id>/`);
- `python -B`, `PYTHONDONTWRITEBYTECODE=1`, reference added to `sys.path` read-only (no `pip install -e`);
- every cache, temp and output path redirected into the run directory;
- integrity `verify.py` runs before and after; any difference fails the run.

Possible blockers to document if found: code writing next to its own files, hard-coded output paths, import-time side effects, a Python environment that would need new packages (use a separate workspace virtualenv, never the reference's).

## Mode 3: Enhanced instrumentation (approval may be needed)
For internals not exposed by mode 2: forward hooks, wrappers, and monkeypatching inside the workspace process. If a change to the reference source is truly unavoidable, it is written up as a proposal under `docs/decisions/` with a patch in `integration_package/patches/` and never applied without explicit approval.

## Model comparison
`experiments/` holds model variants. The debugger compares outputs from the reference baseline and any variant on the exact same image, sequence and ground truth, using versioned schemas in `schemas/`.

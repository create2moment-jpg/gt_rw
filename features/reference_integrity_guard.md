# Reference integrity guard ✅

## What it answers
Can I be sure the original GT project was not modified (not by us, not by tools)? If something did change, what exactly changed?

## How it works
- **Baseline:** a manifest of the reference with size, mtime and SHA-256 of every file, plus every directory and link (94,377 files, 28 GB), stored in `integrity/manifests/`.
- **Verify:**
  ```powershell
  py -I -B tools\integrity\integrity.py verify --quick
  ```
  `--quick` checks size and mtime; without it, files are hashed. Reports go to `integrity/reports/`.
- **Pre-commit guard:** every workspace commit runs the quick check and is **blocked** if the reference changed.
- **Ignore list:** owner-approved paths (`config/reference_project.toml` `[integrity].ignore_globs`) are listed as "ignored" in every report but do not block. Currently the reference's own `.git/` and the separate `model_forensic_pipeline_v2` repo are on it.
- **Incidents** are recorded in `integrity/incidents/`.

## Limits
- The quick mode cannot see a same-size content change with a restored mtime; the full mode can, in about 9 minutes.
- The guard detects; it does not prevent other programs from writing.

## Related
- `PROJECT_RULES.md` §6
- `tools/integrity/integrity.py`
- `tests/test_integrity.py`

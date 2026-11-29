# Patch-based integration ✅ guide · 🟡 first change set

## What it answers
How does work from the workspace (capture adapters, approved fixes) get into the GT project in a way that is reviewable, verifiable and reversible?

## How it works
- **Change sets:** changes are described as change sets in `integration_package/changesets/`.
- **Patch builder:** `tools/integration/make_patch.py` turns a change set into a reviewable patch plus a manifest with hashes, and runs a pre-apply check. It never writes to the reference.
- **Owner applies:** you apply the patch yourself (`git apply`), validate, and roll back with `git apply -R`. Nothing is applied automatically.
- **Edits to existing files** in the reference need a decision record; additive files are preferred.

## Limits
- The first change set (capture adapter into `gt_workbench/`) is built and rehearsed but awaits your review and GPU validation.

## Related
- `integration_package/README.md`
- `roadmap/BACKLOG.md` (guiding philosophy)
- `PROJECT_RULES.md` §4

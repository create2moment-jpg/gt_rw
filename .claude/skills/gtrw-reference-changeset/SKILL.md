---
name: gtrw-reference-changeset
description: Propose a change to the read-only reference model project as a change set in integration_package (decision record, patch, validation, rollback) without touching the reference. Use for any model, config or evaluation change that must happen in the reference project.
---
# Propose a reference change

Rules: `PROJECT_RULES.md` §4 and `integration_package/README.md`. The reference is never edited, run or tested from here.

1. Decision record in `docs/decisions/` with: why, exact files affected, exact expected changes, benefits and risks, validation, rollback.
2. The diff as a patch in `integration_package/patches/` and the change set in `integration_package/changesets/`. Prefer additive files; editing an existing reference file needs the owner's recorded approval.
3. State the effect on **both** consumers of the head: offline GT and online 1v5r (export constraints for 1v5r: static shapes, no data-dependent control flow, QNN-friendly ops).
4. Validation: which run, metric and workbench view proves it; for evaluation changes, a parity test.
5. Status stays "proposed" until the owner approves.

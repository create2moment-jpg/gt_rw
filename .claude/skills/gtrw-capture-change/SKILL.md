---
name: gtrw-capture-change
description: Change capture code safely (danger zone 1 - adapters/capture, adapters/live, hooks, head replay, radar scans, radar point filter) with the bit-identity check before and after. Use for any change that could touch what the model sees or outputs during capture.
---
# Change capture code

## Ground rules (full text: `AGENTS.md` §1 and §5; they win over this file)
- The reference project is read-only: never edit, format, run, test or `git` it. Changes to it only as change sets (skill `gtrw-reference-changeset`).
- Linux (Ubuntu) is the target. No machine paths, no real data, no secrets in git. No location, street, city or vehicle number in any output.
- Five danger zones (`AGENTS.md` §5): capture hooks, security-gated bridges, jobs and caches, schema and evidence store, reference changes. Plus the contracts of `modules/sensor_state` (its `docs/DECISIONS.md`). Ask before changing; review line by line.
- Layers (decision 0013) and supplier names (`tests/backend/test_supplier_names.py`): never add an allowlist entry to get green; move the code instead.
- Never loosen a test, timeout or security check; never add a retry or a skip to hide a problem.
- `tools/dev/check.py` green before every commit. Report the exact commands and real results; never claim what you did not run.

## Why
A wrong hook silently changes the model's input or output. The check below is the only proof that it did not.

## Steps
1. Before the change: make a CPU synthetic capture and keep it.
2. Make the change. Keep torch imported lazily; the adapter runs in the model environment.
3. After: the same capture again; compare with `tools/dev/bundle_diff.py` (volatile fields are allowlisted there). Frame JSON and tensor blobs must be **identical**.
4. On the GPU machine, `compare_bundles` (detections within tolerances) is only for the A6000 comparison: same kept count and detections.
5. Explain-related changes: update `adapters/capture/EXPLAIN_VALIDATION.md`; live changes: `adapters/live/VALIDATION.md`.
6. Escalate (stronger model or line-by-line review) if the change crosses packages or exceeds ~50 lines.

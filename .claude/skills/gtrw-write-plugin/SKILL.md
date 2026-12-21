---
name: gtrw-write-plugin
description: Add or change a switchable gt_rw feature package (plugin manifest, backend routes under /api/x/<name>, a frontend tab, settings, features page) following docs/runbooks/WRITE_A_PLUGIN.md. Use for any new workbench feature or integration.
---
# Write a gt_rw plugin

## Ground rules (full text: `AGENTS.md` §1 and §5; they win over this file)
- The reference project is read-only: never edit, format, run, test or `git` it. Changes to it only as change sets (skill `gtrw-reference-changeset`).
- Linux (Ubuntu) is the target. No machine paths, no real data, no secrets in git. No location, street, city or vehicle number in any output.
- Five danger zones (`AGENTS.md` §5): capture hooks, security-gated bridges, jobs and caches, schema and evidence store, reference changes. Plus the contracts of `modules/sensor_state` (its `docs/DECISIONS.md`). Ask before changing; review line by line.
- Layers (decision 0013) and supplier names (`tests/backend/test_supplier_names.py`): never add an allowlist entry to get green; move the code instead.
- Never loosen a test, timeout or security check; never add a retry or a skip to hide a problem.
- `tools/dev/check.py` green before every commit. Report the exact commands and real results; never claim what you did not run.

## Steps
1. Read `docs/runbooks/WRITE_A_PLUGIN.md` and `docs/architecture/PRODUCT_ARCHITECTURE.md` (decision 0013). Pick the place: built-in, workspace (`integrations/<pkg>/`), installed, or local.
2. A new feature is **off by default** and switchable; supplier-specific knowledge goes into an integration package (`integrations/gtwb_integ_ref`), never into the core.
3. Manifest, routes (`/api/x/<name>`), tab (`static/tab.js` with `mount(root, ctx) -> {unmount}`), settings declared in the settings registry, capabilities declared.
4. Heavy work through the guard and the process pool; caches registered; waits bounded (`AGENTS.md` §5).
5. Every user-facing error names a fix inside the GUI (no environment variables or terminal steps for the user).
6. An external tool (like Model Forensic, or the sensor_state module) is reached as a separate process with a JSON contract, never imported: see decision 0010 and the contract tests of `integrations/gtwb_integ_ref/mf_bridge/`. A new bridge needs its own decision record (skill `gtrw-decision-record`).
7. Tests: backend, frontend runner, contract test against the other side. One `features/*.md` page. Run `gtrw-verify`.

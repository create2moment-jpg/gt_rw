---
name: gtrw-implement-card
description: Implement one card of a gt_rw plan end to end (roadmap/PLUGIN_MIGRATION_PLAN.md, roadmap/HANDOVER_PLAN.md, the sensor_state IMPLEMENTATION_CARDS.md, a backlog item) - read its spec, change only what it lists, add its tests, verify, update the plan. Use when asked to do a card, step or backlog item.
---
# Implement a card

## Ground rules (full text: `AGENTS.md` §1 and §5; they win over this file)
- The reference project is read-only: never edit, format, run, test or `git` it. Changes to it only as change sets (skill `gtrw-reference-changeset`).
- Linux (Ubuntu) is the target. No machine paths, no real data, no secrets in git. No location, street, city or vehicle number in any output.
- Five danger zones (`AGENTS.md` §5): capture hooks, security-gated bridges, jobs and caches, schema and evidence store, reference changes. Plus the contracts of `modules/sensor_state` (its `docs/DECISIONS.md`). Ask before changing; review line by line.
- Layers (decision 0013) and supplier names (`tests/backend/test_supplier_names.py`): never add an allowlist entry to get green; move the code instead.
- Never loosen a test, timeout or security check; never add a retry or a skip to hide a problem.
- `tools/dev/check.py` green before every commit. Report the exact commands and real results; never claim what you did not run.

## Steps
1. Find the card and its **Who**: `Opus` cards and danger-zone cards are prepared, not merged, by Copilot; `Copilot + review` needs a line-by-line review before merge. Check "after" and blockers.
2. Read every document the card names, the code it touches and the matching `features/*.md` page. List what is unclear; never invent interfaces.
3. Plan in a few lines: files, tests, settings, schema or version steps.
4. Implement in small steps. Use the specific skill when it applies: `gtrw-write-plugin`, `gtrw-capture-change`, `gtrw-reference-changeset`, `sensor-state-add-fact`, `sensor-state-add-reader`.
5. Add the listed tests plus failure paths. A new feature also gets its `features/*.md` page and the module map line in `AGENTS.md`.
6. Run skill `gtrw-verify`.
7. Mark the card's status in its plan and write a short status note where the plan keeps them.

## Report
Card, files, commands with real results, behaviour changes (the card must say if behaviour may change), open risks.

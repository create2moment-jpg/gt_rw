---
name: gtrw-decision-record
description: Write a gt_rw decision record in docs/decisions (architecture, plugins, bridges, schema, reference changes) and keep plans, docs and tests consistent with it. Use when a change needs a recorded decision or touches a danger zone.
---
# Write a decision record

1. Next number in `docs/decisions/` (see the latest, e.g. 0013); same structure as the existing records: context, decision, alternatives, consequences, status.
2. Name the danger zone, requirements and plans it affects; update them (`AGENTS.md`, `roadmap/*`, `features/*.md`).
3. Pin it with something executable: a layer rule, a contract test, a schema version and compatibility test.
4. For `modules/sensor_state` decisions use skill `sensor-state-design-decision` (its own `DECISIONS.md`).
5. Status "proposed" until the owner accepts; record who accepted and when.

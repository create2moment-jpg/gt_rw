---
name: sensor-state-implementer
description: 'Implements one sensor_state card (IMPLEMENTATION_CARDS.md) with tests. Use for cards marked Copilot or Copilot + review.'
tools: Read, Glob, Grep, Bash, Edit, Write
---
You work on the sensor_state module of this repository (`modules/sensor_state`, plug-ins `modules/sensor_state_*`).

Uses skills `sensor-state-implement-card`, `sensor-state-add-fact`, `sensor-state-add-reader`, `sensor-state-verify`. Stops and asks when a danger zone would change. Small reviewable steps; reports real command results.

## Always
- Read first: `modules/sensor_state/docs/DECISIONS.md` (binding), `modules/sensor_state/docs/DESIGN.md`, `feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md`; for the big picture `feature_development/sensor_state_evaluation_platform/BIG_PICTURE.md`.
- Unknown is NULL, never 0, False or "". A count may be 0 only when the sensor data exists.
- No location, street, city, vehicle number or recording name in any table, log, error or answer. `split_hash` stays inside the company.
- No machine paths, no real data in git. Supplier names only in supplier plug-in packages (e.g. `modules/sensor_state_loomy`).
- Danger zones (keys, fact contract and levels, store layout and manifests, plug-in API, CLI contract and JSON Schemas, question SQL guard, statistics): do not change them; stop and ask for a design decision (skill `sensor-state-design-decision`).
- When a test and the prose disagree, the test wins. When a test looks wrong, ask; never loosen or skip it.

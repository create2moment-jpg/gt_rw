---
name: sensor-state-add-fact
description: Add or change a fact group of the sensor_state module (one Python file with a spec and compute(ctx)), including units, unknown rules, version, tests and an eye check. Use for any new object, frame, track or recording property such as "distance to the ego path" or "camera blur".
---
# Add or change a fact

## Always
- Read first: `modules/sensor_state/docs/DECISIONS.md` (binding), `modules/sensor_state/docs/DESIGN.md`, `feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md`; for the big picture `feature_development/sensor_state_evaluation_platform/BIG_PICTURE.md`.
- Unknown is NULL, never 0, False or "". A count may be 0 only when the sensor data exists.
- No location, street, city, vehicle number or recording name in any table, log, error or answer. `split_hash` stays inside the company.
- No machine paths, no real data in git. Supplier names only in supplier plug-in packages (e.g. `modules/sensor_state_loomy`).
- Danger zones (keys, fact contract and levels, store layout and manifests, plug-in API, CLI contract and JSON Schemas, question SQL guard, statistics): do not change them; stop and ask for a design decision (skill `sensor-state-design-decision`).
- When a test and the prose disagree, the test wins. When a test looks wrong, ask; never loosen or skip it.

## Before writing code
- Is it really a fact? Facts describe the world and never use model output (scope `run` is for that). Does an existing group already hold it?
- Name columns with the unit at the end (`_m`, `_m_s`, `_deg`, `_s`, `_ms`). Write for each column: meaning, unit, when it is unknown, source, trust level.
- Decide the level (recording, frame, object, track, or a registered level) and what the fact needs (sensors, other facts). Settings go into the spec's params with defaults; never invent values for a profile.

## Write it
1. Copy the most similar file in the facts package. One file per group; no change anywhere else is needed (the registry finds it).
2. `compute(ctx)`: use `ctx.input(...)` (already lined up by key), `ctx.params`, `ctx.problem(...)` for anything left out. Pure calculation: no files, no globals, no printing.
3. Changing an existing calculation: raise the group's version (the source-hash test will remind you).

## Prove it
- Synthetic scene with values calculated by hand, including the unknown cases.
- Real sample (when available): counts plausible, share of unknown per column reported.
- Trust level A only after 20 real cases checked by eye; write the list into the status note.
- Run `sensor-state-verify`.

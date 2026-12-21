---
name: sensor-state-implement-card
description: Implement one card of the sensor_state implementation plan (IMPLEMENTATION_CARDS.md) end to end - read its spec, change only the listed files, add the listed tests, verify, report. Use when asked to work on a card such as S1.2 or "the next card".
---
# Implement a sensor_state card

## Always
- Read first: `modules/sensor_state/docs/DECISIONS.md` (binding), `modules/sensor_state/docs/DESIGN.md`, `feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md`; for the big picture `feature_development/sensor_state_evaluation_platform/BIG_PICTURE.md`.
- Unknown is NULL, never 0, False or "". A count may be 0 only when the sensor data exists.
- No location, street, city, vehicle number or recording name in any table, log, error or answer. `split_hash` stays inside the company.
- No machine paths, no real data in git. Supplier names only in supplier plug-in packages (e.g. `modules/sensor_state_loomy`).
- Danger zones (keys, fact contract and levels, store layout and manifests, plug-in API, CLI contract and JSON Schemas, question SQL guard, statistics): do not change them; stop and ask for a design decision (skill `sensor-state-design-decision`).
- When a test and the prose disagree, the test wins. When a test looks wrong, ask; never loosen or skip it.

## Steps
1. Open `feature_development/sensor_state_evaluation_platform/IMPLEMENTATION_CARDS.md`, find the card. Check its **Who**: a card marked **Opus** is not yours to merge; prepare only if asked. Check "after" and blockers (⛔).
2. Read every document the card names as spec, and the existing code it touches. List what is unclear; do not invent interfaces.
3. Plan in 3-6 lines: files to change, tests to add, which fact group versions rise.
4. Implement in small steps. A new fact, reader or measure follows its own skill (`sensor-state-add-fact`, `sensor-state-add-reader`).
5. Add the tests the card lists, plus one for each failure path (missing sensor, missing track, empty input).
6. Run skill `sensor-state-verify`. All green before you report.
7. Update the card's status in `IMPLEMENTATION_CARDS.md` and add a short note in `feature_development/sensor_state_evaluation_platform/status/` (date, what, commands, results, open points).

## Report
Card, files changed, commands run with real results, numbers that changed and why, open risks. Never claim a test passed that you did not run.

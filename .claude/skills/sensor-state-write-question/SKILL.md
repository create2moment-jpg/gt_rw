---
name: sensor-state-write-question
description: Turn a plain-language question about model quality (e.g. "how well do we see oncoming cars in the next lane within 40 m at night?") into a sensor_state question file with the six slots Who, Change, Rule, Measure, Split, Against. Use for analysis requests, release gates and new starter questions.
---
# Write a question

## Always
- Read first: `modules/sensor_state/docs/DECISIONS.md` (binding), `modules/sensor_state/docs/DESIGN.md`, `feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md`; for the big picture `feature_development/sensor_state_evaluation_platform/BIG_PICTURE.md`.
- Unknown is NULL, never 0, False or "". A count may be 0 only when the sensor data exists.
- No location, street, city, vehicle number or recording name in any table, log, error or answer. `split_hash` stays inside the company.
- No machine paths, no real data in git. Supplier names only in supplier plug-in packages (e.g. `modules/sensor_state_loomy`).
- Danger zones (keys, fact contract and levels, store layout and manifests, plug-in API, CLI contract and JSON Schemas, question SQL guard, statistics): do not change them; stop and ask for a design decision (skill `sensor-state-design-decision`).
- When a test and the prose disagree, the test wins. When a test looks wrong, ask; never loosen or skip it.

## Six slots
| Slot | Fill with |
|---|---|
| Who | condition in the portable SQL subset on fact and run columns (comparisons, AND/OR/NOT, IN, BETWEEN, IS NULL, LIKE, CASE, abs) |
| Change | what-if on predictions, if any (derived run) |
| Rule | one or more matching rules (strict and relaxed shows how much is "almost found") |
| Measure | from the measure list (recall, precision, position/speed/yaw error, frames until found, ...) |
| Split | columns or named groups (night/day, distance bands) formed when asking |
| Against | another run, `rest`, `similar` objects, or a limit |

## Checklist
- Write the question in words first (`text`). Then `about`: objects (recall, errors) or predictions (false objects).
- Precision and false objects: the condition may only use columns that also exist for predictions.
- Measures on matched boxes only (yaw, size) hide the misses: always add recall next to them.
- Set `min_objects` and `min_recordings` (defaults 100 and 20). Below that the answer is "not enough data", never a number.
- The answer reports an unknown share (objects where Who could not be decided). A large share means the facts are missing, not that the model is good.
- A gate needs an absolute limit or "not worse than the last release" and is frozen before the candidate is evaluated.
- Put the file into the question catalogue with a version; a changed meaning is a new version.

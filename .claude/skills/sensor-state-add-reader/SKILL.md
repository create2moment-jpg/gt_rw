---
name: sensor-state-add-reader
description: Add a dataset reader or a prediction reader to sensor_state as a plug-in (e.g. another dataset format, the project prediction saver, gt_rw runs, Azure evaluation dumps). Use when data from a new source must enter the module.
---
# Add a reader

## Always
- Read first: `modules/sensor_state/docs/DECISIONS.md` (binding), `modules/sensor_state/docs/DESIGN.md`, `feature_development/sensor_state_evaluation_platform/MODULE_INTERFACE.md`; for the big picture `feature_development/sensor_state_evaluation_platform/BIG_PICTURE.md`.
- Unknown is NULL, never 0, False or "". A count may be 0 only when the sensor data exists.
- No location, street, city, vehicle number or recording name in any table, log, error or answer. `split_hash` stays inside the company.
- No machine paths, no real data in git. Supplier names only in supplier plug-in packages (e.g. `modules/sensor_state_loomy`).
- Danger zones (keys, fact contract and levels, store layout and manifests, plug-in API, CLI contract and JSON Schemas, question SQL guard, statistics): do not change them; stop and ask for a design decision (skill `sensor-state-design-decision`).
- When a test and the prose disagree, the test wins. When a test looks wrong, ask; never loosen or skip it.

## Rules
- A reader turns one format into the common form. It never computes facts and **never removes labels** (also not outside a model range); what it cannot place it reports.
- Supplier-specific readers live in their own package next to the module (pattern: `modules/sensor_state_loomy`), declare the plug-in API range they support, and are enabled explicitly (config or `--plugin`).
- Dataset readers deliver `label_set`, `frame_clock` and a content `fingerprint` per recording. Prediction readers deliver the run's limits (score, max boxes, range) or leave them unknown, and list **every evaluated frame, also empty ones**.
- Recording names may contain the vehicle number: take `split_hash` only; refuse and never log anything else.

## Steps
1. Write down the source's fields, units, coordinate frame and time base; mark what is missing.
2. Implement the port (see the ports module and an existing reader). Keep file access inside the reader package.
3. Tests: the common reader tests must pass unchanged; a small fixture written with the source's own schema (no real data in git); a privacy test with planted personal values.
4. Copy test: the package's tests pass when it is copied alone next to the core package.
5. Run `sensor-state-verify`.

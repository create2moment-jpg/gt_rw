---
name: sensor-state-design-decision
description: Change or add a binding design decision of sensor_state (keys, fact contract, levels, store layout, plug-in API, CLI contract, question SQL, statistics, versions) - write the decision record, update interface, requirements and cards, add the contract test. Use whenever work would touch a danger zone or a new interface (IF-xx) is defined.
---
# Make a design decision

1. State the problem and what breaks without a decision; name the requirement (M-xx) and interface (IF-xx).
2. List 2-3 options with cost now and cost of changing later. Prefer the option that keeps later changes additive.
3. Write the record in `modules/sensor_state/docs/DECISIONS.md` (next DR number; one row: decision, instead of, why now). Never edit an old record; supersede it.
4. Update `MODULE_INTERFACE.md` (tables, commands, versions), `MODULE_REQUIREMENTS.md` (check per requirement), `BIG_PICTURE.md` (interface status), and add or change cards in `IMPLEMENTATION_CARDS.md`.
5. Pin it with an executable contract: a test, a JSON Schema or an architecture rule. Prose alone is not a decision.
6. Version: which of the six versions (layout, core tables, fact group, CLI contract, plug-in API, package) changes, minor or major.
7. Owner choices: give a recommended default; mark it "(default, owner may change)".

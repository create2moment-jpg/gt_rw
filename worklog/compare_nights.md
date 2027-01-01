# Compare several nights

Goal: one button that puts two or more nights side by side, in the Scorecard and in the player.

- Decision: copy the runs with the module's own `link` and `take-run` into `_compare/<dataset version>` beside the nights. Rejected: reading several results folders at once (every page and query assumes one).
- The client names a run of Run Control, never a path. Only nights in a folder of their own, not running, with the same scene facts.
- The chosen nights are remembered as runs, so a night that is matched later or again joins by itself.
- All rows of the table use one label kind; each row is the pair with the reference from `metrics/run`, the same numbers as the comparison of two.
- Files: `night_compare.py`, `compare_nights.js`, `compare_nights_logic.js`, `compare_group.js`; tests `test_night_compare.py`, `test_compare_nights.js`.

Not verified: real nights of hundreds of recordings on the A6000 (copy time, calculation time per pair).
Next action: the owner tries it there after the second night.

# C4 Error budget tables

Rules for every card and status: [README.md](README.md).

- Goal: one cause per miss and per false box, counted.
- Steps: run `why` and `weakspots` on the full run with default limits; export cause x class x sector x range band x label kind; add ten example
  scene links per cause (links by `split_hash` only, inside the company).
- Acceptance: every miss and every false box has exactly one cause; the totals equal the miss and false counts of C3 at the same rule.
- Must not: change a limit in `why_config.py`. Limits are domain values; a change is an owner decision.

## Result

# Sequence for four weeks

Applies to: all. Status: **proposal of 2026-12-28**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

| Week | Step | Who | Needs | Stop rule |
|---|---|---|---|---|
| 1 | T1 rehearsal, then T2 night and parity with the project's evaluation | owner + Copilot (target) | handover as written | parity difference unexplained after one day: stop, send log to Opus; never tune |
| 1 | C1 GT runtime checks, C2 saturation counts | Copilot (target) | `cards/` | each is done in under an hour or escalated |
| 1 | Design: oracle table; ignore-aware matcher version; points in predicted boxes | Fable / Opus (here) | this review | design fits on two pages each, with a hand-calculated test |
| 1 | Answer questions 1-5 | owner | the owner questions in README.md | none; without Q1 the ruler cannot be frozen |
| 2 | C3 rule variants, C4 error budget tables, C5 radar-off evaluation, C6 ignore-filter evaluation | Copilot (target) | night finished | tables only, no interpretation |
| 2 | Implement the oracle table from the design | Copilot, review by Opus | design | numbers equal the hand-calculated test |
| 2 | **Decision meeting**: read the table of topics/error_budget.md, pick at most two levers, write the pain-point cards | owner + Opus | C3-C6 | no material bucket: pick hygiene (R-5 inside R-3), stop adding ideas |
| 3 | Change sets for the chosen levers (patches in `integration_package/changesets/`) | Opus designs, Fable only if the design is contested | decision | each change set has an off switch and a "bit-identical when off" test |
| 3 | One training with EMA saved beside the raw weights; baseline seed repeat if the budget allows | owner (target or cloud) | change sets | loss or metric diverges from baseline in the first epoch: stop and inspect |
| 3 | GT side: G-2 four numbers; G-3 forward-only association on stored predictions | Copilot runs, Opus writes the tracker core | T5 solved, GT checkpoint | added-false >= recovered: stop G-3 |
| 4 | Evaluate with the frozen ruler; regression check FIXED / BROKEN; teacher gate for L3 | owner + Copilot; Opus reads | week 3 runs | a gain inside the seed / sequence interval is reported as "no effect" |

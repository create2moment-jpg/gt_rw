# 0004: Benchmark models through our own evaluator and a frozen contract

- **Status:** draft (2026-12-07; owner scope of 2026-12-07 recorded in `docs/architecture/MODELBENCH_DESIGN.md` §0).
- **Changes to the reference:** none.
- **Scope:** the offline GT model only; the aim is state-of-the-art ground-truth labels. For internal decisions now,
  possibly shown externally later.

## Context
Published leaderboard numbers use other sensors, ranges and classes. The project's own evaluators already disagree
(top-256 vs top-300, BEV vs 3D matching, ignore handling; DD-07). External model repositories pin incompatible
software stacks.

## Decision
1. One framework-neutral, stdlib-only evaluator in this workspace (`backend/gtdebug_backend/modelbench/`).
2. Models hand over a prediction file (`gtbench.predictions`); the workspace never imports external model code.
3. A committed comparability contract pins frames, labels, classes, range, protocol and the reference files that
   define them. Drift blocks evaluation until acknowledged or superseded.
4. A model registry records provenance, licence and when each outside entry was last checked.
5. Leaderboard numbers are never compared with ours.

## Consequences
- Numbers are comparable only within one contract sha and evaluator version.
- The evaluator mirrors the reference metric but is a second implementation: it must be checked against an evaluate
  run (phase P1) and the official devkit (phase P2) before its numbers are quoted.
- Where the design draft and the reference metric differed, the reference was followed (`schemas/modelbench_v1.md`).

## Alternatives not taken
- An mm* monorepo with all models: conflicting stacks, high upkeep.
- Training our model on nuScenes: expensive and outside decision 0001.

## Open
Licence for using public datasets and weights internally; the frozen population (manual TEST?) and who signs off a
superseding contract; the operating score threshold used to emit labels.

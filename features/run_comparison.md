# Run comparison ✅ (tab 9)

## What it answers
What changed between two runs on the same frames (two checkpoints, two configs, before and after a fix): which detections improved, regressed, appeared or disappeared, and which GT objects changed status?

## How to use
1. Choose run A and run B in the top bar.
2. Open **Compare**: side-by-side BEVs, a change table and tiles.

| Change label | Meaning |
|---|---|
| improved | FP became TP |
| regressed | TP became FP |
| same_tp / same_fp | Unchanged status |
| moved | Matched a different GT |
| appeared / disappeared | Only in one run |

GT status changes (TP↔FN) are listed separately. The Overview shows aggregate deltas.

## What it needs
Two bundles over the same sequences and frames. Different configs can be compared (detections only); a warning is shown when the configs differ (W6), or when the runs were started with different workbench settings ([solutions.md](solutions.md)).

## Limits
- Pairing is greedy by centre distance and same class.
- Internals such as queries are not paired across runs, because slots are not comparable between checkpoints.

## Related
- `backend/gtdebug_backend/compare.py`
- `docs/research/ROADMAP.md` (experiment protocol)

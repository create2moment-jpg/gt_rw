# Trace diff between two runs ✅ (W21; FP Backtrace "diff vs run B", Compare "diff" link)

## What it answers
**Why does checkpoint B produce this FP and A not (or the other way round)?** The same object is aligned in both runs
on one frame and the two evidence chains (FP backtrace links 1-11) are compared link by link; what changed is ranked by
magnitude with a one-line summary per link.

## How it works (`backend/gtdebug_backend/explain/diff.py`, `DIFF_VERSION = trace-diff-1.0.0`)
1. **Alignment** (both runs must contain the frame):
   `given` (explicit B detection, e.g. from a Compare pair) → `gt_match` (the A object's GT — its TP match, or the GT asked
   for — matched in B; GTs paired by id when both frames have identical GT id lists, else by track id) →
   `nearest_detection` (same class within `radius`, default dist_thr) → `nearest_slot` (B query slot whose last-layer
   box is within the radius: explains why B did not decode / output it) → none (`aligned` false, only the A side).
2. **Diff per link**: outcome (status, score, class, GT distance, decoded), output (logit margin, rank, class margin,
   top-k / threshold keep), origin (slot group, lineage length, GT lost, boost), layers (crossing layer, score per layer,
   self-attention share, driver), where it looked (sample point shift, OOB maps), what it saw (ablation drop and
   contribution share per sensor group, largest per-map/layer change, Δscore per ablation), who it talked to (attention
   to the competitor, no-self-attention Δ, duplicates), matching (assigned, wins, Hungarian margin total / box / label /
   bias / per term, deciding term; skipped when the GT is > 8 m away in both), memory (kept, kept by boost, selection
   score, FP continuation), sensors (points in the box), verdict (top factor, factor weights).
3. **Magnitude** ∈ [0, 1]: numbers |Δ| / scale (score 0.3, logit margin 2, rank 50, class margin 3, layer score 0.3,
   shares 1, ablation drops 0.3, Hungarian margin 2, shift 3 m, attention 0.2, counts 5, factor weights 1), flips fixed
   (status 1.0, decoded 0.9, top factor 0.8, wins GT 0.7, ...). Link magnitude = largest change. A reading order, not a
   statistic.

## How to use
- **FP Backtrace**: pick run B in the header, switch the toolbar to **diff vs <run B>**. Header: alignment method and
  distance, headline ("A FP (score .., top factor ..) → B .. Largest change: .."), A and B sides; left: links ranked by
  magnitude with one-line summaries, then the top-15 changes (A, B, Δ, magnitude); right: factors and link summaries of
  each side.
- **Compare**: improved / regressed rows have a **diff** link → FP Backtrace in diff mode for that pair (the B detection
  of the pair is used, method `given`).
- Route: `GET /api/x/explain/runs/{A}/frames/{seq}/{i}/diff?run_b=B&det=<id> | slot=<n> | gt=<id> [&b_det=&radius=]`.

## Example (synthetic_explain = variant b vs synthetic_explain_a = variant a, seq_0001 frame 4)
Compare row "regressed" det 1 → det 21: `A TP (score 0.981, top factor memory_carryover) → B FP (score 0.402, top factor
duplicate). Largest change: Outcome: score 0.981 → 0.402; status TP → FP; distance to the nearest same-class GT
0.064 → 0.305`, followed by output stage (logit margin 4.76 → 0.45, rank 1 → 21), layer evolution (score at layer 0
0.88 → 0.31), memory, query origin (A: memory slot carried 4 frames; B: a fresh slot), verdict (memory_carryover →
duplicate), matching (B never assigned the GT: trained as background), what it saw (lidar/camera ablation drops grow).
Planted memory carry-over FP of A (seq_0001): B has no detection there, the nearest B slot (0.6 m) scores 0.004:
`status FP → NOT_DECODED`, `logit margin 0.741 → −4.74`, `frames carried in memory 10 → 4`.

## Verified
`tests/backend/test_explain_population.py` (TraceDiffTests, route test): identical runs give no change; TP alignment by
GT; GT targets; explicit B detection; FP alignment within the radius; ranking monotone; status flips rank first with
magnitude 1; synthetic margin change has Δ −1 and magnitude 0.5. Variant runs come from
`tools/synth/make_synthetic_run.py --seed 21 --variant a --profile explain --explain --sensors` (same scene, other
predictions); `artifacts/runs/synthetic_explain_a` was generated with its CLI (2 × 20 frames, no images).

## Limits
- One frame at a time; alignment is geometric (no track association across runs beyond the GT pairing).
- Both runs need the same frame ids; the GT must be the same scene for `gt_match` to be meaningful.
- Ablations exist only for attributed slots in each run; a link whose evidence is missing on one side shows the
  availability flip (magnitude 0.2-0.5), not a value change.
- Magnitude scales are fixed heuristics.

## Related
`features/fp_backtrace.md`, `features/fp_population.md`, `features/run_comparison.md`

# R-6 Duplicates and class confusion, inference-only

Status and result: [README.md](README.md) of this folder. Class: S to measure, S to try; certainty low until measured.

## Plan
- **Mechanism:** one box per query, no suppression at decode (`SD/fusion_head.py:126-180`). A memory query and a fresh query (or radar query) on the
  same object are separated only by training (memory bias -1.25, `TC/:500`). Class-aware AP punishes a right box with a wrong class twice.
- **Kill experiment (S):** shares of `duplicate` and `wrong class` causes in `why`. Small: stop.
- **If large:** class-agnostic distance suppression in post-processing (outside the QNN graph, no export risk) as a what-if on stored predictions
  first. Then the training-side fix (contrastive DN, OPP-16).
- **Not worth it for F1:** per-class score thresholds. evil picks the working point itself. They matter for track birth (0.35 for every class), which
  is a tracking-metric question; replay it offline before touching the model.
- **GT model:** same measurement; for GT the offline tracker (G-3) removes duplicates anyway.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **The study calls this plan "partly contradicted". It is not:** the plan measures first and names the training fix as the second step. The training fixes now have their own plans: R-8 (quality in the score) and R-11 (ring denoising). R-6 stays the measurement and the inference-only what-if.
- **One more count for the same table:** false boxes by distance to the nearest label (0-1, 1-2, 2-5, over 5 m). It is the kill test of R-11.

### Prompt for Copilot (Terra)
Measurement: card C4 (exists). Prompt for the suppression what-if follows when the error table selects this plan.

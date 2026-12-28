# R-4 Localisation path: iterative reference refinement, then radar-query content

Status and result: [README.md](README.md) of this folder. Class: architecture; M each; certainty medium.

## Plan
- **Mechanism:** every layer samples at the start point (`SD/fusion_head.py:1001`), one point per map, residual up to +-10 m. For a learned query the
  start can be metres off, so all four layers look at the wrong place. Radar queries start on a 2 m heatmap peak with an 8 m suppression radius
  (`TC/:295,404`), zero content unless ROI pooling is on (`radar_query_roi_pooling = False`).
- **Why it ranks here:** it is the lever aimed at what F1 at 1 m actually measures. Published support, from memory and not transferable as numbers:
  Deformable DETR (Zhu et al., ICLR 2021) and DINO "look forward twice" (Zhang et al., ICLR 2023) for refinement; Sparse4D (Lin et al.) for keypoint sampling.
- **Retrain:** yes. **QNN risk:** low for refinement (adds a detach and a re-projection per layer: more ops per layer, static shapes; latency to
  profile). Medium for ROI-pooled content.
- **Kill experiment (S):** in the error budget, the distribution of radial error of *paired* boxes by query origin and range. If paired boxes are
  already well inside 1 m at the ranges that carry most labels, refinement cannot raise F1. Needs query origin per prediction (missing, topics/error_budget.md).
  Without it: per-layer boxes from one capture (Sparse internals view), a hint only.
- **Prediction:** "position error shrinks little or not at all from layer 1 to layer 4 for learned-origin queries, and more for memory-origin queries."
- **GT model:** same code, same change; there the gain should be larger for far objects (896 static anchors, `GT/:222`).

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

# Sparse internals ✅ (ext tab "Sparse Internals")

## What it answers
What did the sparse-detection head (`SD/`) do internally, per frame and over the run: how many slots survive each cut,
which slots Hungarian matching gives the GTs to (and how stable that is across layers), which slots memory keeps only
because of the active-track boost, how well the decoder denoises DN queries per class and noise level, and which sensors
carry the cross-attention updates.

## How to use
Toggle **this frame** / **run aggregates** in the toolbar.

**This frame**
- **Top-k funnel**: N slots → top-k (decoded) → output → score ≥ threshold, by slot group; memory kept, kept only by the
  boost (and how many of those are FPs now), track decisions (birth / continue / miss / kill); the detections nearest the
  score threshold (click → selects it; the link opens the FP Backtrace).
- **Hungarian assignment**: matrix of total matching cost for slots near GTs (assigned slots + detections above the
  threshold) × GT rows at the last layer; assigned cells outlined, per-term costs in the tooltip; assignment changes per
  layer pair and GTs whose winning slot changes.
- **DN replay**: BEV with segments from each noisy DN reference to its last-layer prediction (colour = noise group) and
  a table of error per noise bin and class plus the error per layer.
- **Score distribution** per slot group.

**Run aggregates** (computed once per run and parameters, cached by a content key)
- Funnel per frame; memory keep, kept-by-boost rate, the share of FPs whose parent slot was kept by the boost and the
  share of boost-kept slots that are FPs in the next frame.
- **Top factor per FP** (light FP-backtrace over every FP; measured vs rule-based) and, on synthetic runs, the
  planted-cause recovery table.
- Score and max-logit histograms per slot group; contribution share per layer × map (TP vs FP), by class and distance;
  out-of-map sampling rates; assignment switches and cost-term histograms; DN error vs noise per class.

## What it needs
- Funnel and score histograms work on every run (top-k from the decoded detections, memory from
  `memory_selected_slots`); `explain_topk` adds the measured funnel, `mem.kept_by_boost` and `trk.decision`.
- `explain_logits` (logit histograms), `explain_matching` (+ GT), `explain_dn` (+ GT), `explain_contrib`
  (shares, OOB). Each missing piece renders as an explained empty card with the capture flag.
- Backend routes under `/api/x/explain/runs/{run}/`: `internals`, `frames/{seq}/{i}/funnel|matching|dn|contrib`.

## Limits
- The run aggregate samples at most 400 frames and traces at most 800 FPs; the first load takes a few seconds.
- Cost-term histograms use the assigned pairs at the last layer only.
- DN error is the BEV centre error to the source GT; size, yaw and class denoising are in the per-query payload only.
- On synthetic runs the internals are simulated (`tools/synth/explain_synth.py`), so their numbers say nothing about
  the real model.

## Related
- `features/fp_backtrace.md`, `docs/architecture/EXPLAIN_DESIGN.md`, findings F-01, F-21, F-30, F-32, F-66

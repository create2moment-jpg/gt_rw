# Capture overview ✅

## What it answers
How good is this run overall, per class, and is the objectness calibrated? What is this run (config, checkpoint, capture level)?

## How to use
Open **Capture overview**. It is about the capture chosen in the top bar; the results of an evaluated model over a test set are in the [Scorecard](scorecard.md). It shows:
- **Run card:** metadata such as config, checkpoint, capture level and source.
- **Model card:** queries/slots, layers, cameras, feature maps, BEV range, and model notes from the capture profile.
- **Totals:** TP/FP/FN, precision and recall at the current thresholds, with deltas against run B.
- **Per-class table and chart.**
- **Calibration curve:** objectness bin vs precision (labelled *correlation*).
- **Worst frames:** also shown as markers on the bottom timeline.

Thresholds (score, centre distance) are global filters and change every view.

## What it needs
Any bundle. The summary is computed by the backend over all frames, in about 1 s for 80 frames.

## Limits
- Matching is greedy centre-distance, mirroring the reference detection matcher, not evil's matcher. Numbers can differ from evil reports (finding F-54).
- Calibration bins are over all decoded detections.

## Related
- `backend/gtdebug_backend/summary.py`, `matching.py`
- `docs/ground_truth/12_evaluation_and_visualization_infra.md`

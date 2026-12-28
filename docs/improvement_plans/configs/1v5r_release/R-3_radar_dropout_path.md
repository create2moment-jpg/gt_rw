# R-3 One correctness retrain for the radar path

Status and result: [README.md](README.md) of this folder. Class: definite train / inference inconsistencies; M; certainty of the bug high, of the gain medium-low.

## Plan
- **Content:** F-56 (per-sample guard), F-62 (radar aux loss masked on dropped samples), F-64 (ignore, not delete), F-65 (steady dropout of 11
  steps vs 10-frame sequences, `TC/:443-445`), F-23 (DN masks), F-49. Add **EMA** (R-5) only as a separate arm, or the attribution is lost.
- **Honest expectation:** these touch about 10 % of the training samples. In nominal evaluation (no outage) the effect may be within seed noise.
  The value is a *sound baseline* and correct behaviour in radar outage, not a certain F1 gain. Rank it here because every later radar experiment
  (W47-R R6-R8) is uninterpretable without it (the backlog already says so: R5 before R8).
- **Retrain:** yes. **QNN risk:** none (training only).
- **Kill experiment (S):** card C5: evaluate the existing checkpoint with radar dropped at inference. If FC1-sector quality without radar is already
  close to what a camera-only model reaches, the dropout path works well enough and R-3 becomes hygiene.
- **Workbench:** two results folders side by side (needs T3), `drop_radar` / `radar_off` head-only re-runs.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

# R-5 Weight EMA, alone

Status and result: [README.md](README.md) of this folder. Class: training; M; certainty medium; cheapest training lever.

## Plan
- **Mechanism:** 5 epochs (`SDT/model.py:198`), cosine schedule, noisy auto labels, Hungarian matching. An averaged model is the standard remedy for
  the last-step noise in this regime; it is common practice in DETR-family and YOLO training (from memory, no number claimed). Absent here (the brainstorm of 2026-12-28).
- **Retrain:** yes, but it can run inside any other retrain as a second saved checkpoint: evaluate EMA and raw weights of the *same* run. That
  makes it nearly free and perfectly controlled.
- **QNN risk:** none for the float model; BatchNorm statistics must be taken from the EMA model consistently and QAT (`max_epochs` qat 4) must start
  from the EMA weights. One check on the convert step.
- **Kill experiment:** EMA vs raw from one run. No difference beyond the interval by sequence: drop.
- **GT model:** identical, no export concern.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

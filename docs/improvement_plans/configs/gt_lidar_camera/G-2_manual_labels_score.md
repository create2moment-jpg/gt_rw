# G-2 Score the GT model against manual labels only, with ignore regions honoured

Status and result: [README.md](README.md) of this folder. Class: evaluation; S; certainty high.

## Plan
- **Mechanism:** most training and test labels are auto labels. Agreement with them measures similarity to the previous labeller, not label quality.
  F-85 means far false boxes near ignore boxes are neither trained away nor (with the filter off) forgiven.
- **Experiment:** same checkpoint, four numbers: manual / auto x ignore filter on / off. Prediction: "the manual-label number is lower and the ranking
  of error causes differs".
- **Workbench:** `label_kind` already exists on recordings (`SS/core/model.py:35`).

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

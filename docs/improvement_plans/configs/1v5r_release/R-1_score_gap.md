# R-1 Decompose the ruler before believing any number

Status and result: [README.md](README.md) of this folder. Class: evaluation artefact; S; certainty: high that the gap exists, unknown how large.

## Plan
- **Mechanism:** topics/scores.md. Class-aware matching doubles the cost of a class confusion; 1 m absolute matching doubles the cost of a range error;
  ignore-region predictions are counted false; labels the sensors cannot see are counted missed.
- **Retrain:** no. **QNN risk:** none.
- **Cheapest kill experiment:** re-score the *same* stored predictions under rule variants (distance 0.5/1/2/4 m, class-agnostic, FC1 sector vs
  radar-only sector, range bands, manual vs auto labels) plus one project evaluation with `filter_predictions_in_ignore_regions=true`.
- **Prediction to write down first:** "F1 at 2 m class-agnostic is clearly higher than F1 at 1 m class-aware beyond 60 m, and the difference is
  larger in the radar-only sector." If the curves are flat across rules, the model's problem is existence, not placement, and R-4 / R-6 lose rank.
- **Workbench:** Metrics view per rule; `why` coarse groups "too far off" and "wrong class" (`SS/metrics/why_config.py`, `COARSE`).
- **GT model:** same code and same artefacts; for GT the ignore tolerance question is sharper (F-85).

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
No own prompt. The cards hold them: [C3](../../cards/C3_the_same_predictions_under_the_existing_rules.md) (rules, bands, sectors), [C4](../../cards/C4_error_budget_tables.md) (causes), [C6](../../cards/C6_project_evaluation_with_and_without_the_ignore_filter.md) (project evaluation with and without the ignore filter).

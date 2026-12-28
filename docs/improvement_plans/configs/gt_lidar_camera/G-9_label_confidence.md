# G-9 Label confidence per box and track, from a small model after the fact

Status and result: [README.md](README.md) of this folder. Class: post-processing, own module; S, no detector training; certainty medium. **New plan of 2026-12-28 (verdict).** Related: OPP-26, OPP-20, L3 of topics/gt_to_release.md, SS-3.

## Plan
- **Problem and mechanism (code).** The score of a GT-model box says "which class" (`SD/fusion_head.py:126-178`), not "is this box right". The teacher gate, the ignore band for weak pseudo labels and the choice of what a human should look at all need one trustworthy number per box and per track.
- **Evidence.** [read in a paper by the study] a small model on box features, point counts and overlaps separates true from false boxes much better than the score: AUROC .862 to .963 for one detector, and 43 real annotation errors in the top 100 suspects against 6 by score; for a weaker detector almost no gain (28 against 27) ([LMD](https://arxiv.org/abs/2306.07835)). About five features were nearly enough.
- **Change.** A new, independent package `modules/label_confidence/` (numpy only). Features per box: score, range, lidar points in the box, length, width, track length, mean score of the track, score of the same track in the frames before and after. Target: "has a manual label within the match rule". Model: logistic regression first (transparent, no new dependency); a tree model only if the owner allows the dependency and the simple model already wins.
- **Data rule.** Fit only on manual-label clips the detector did not train on (about half overlap, documentation). Split by recording, never by frame. **Never fit, tune or pick a limit on the 340 TEST sequences.**
- **Depends on SS-3** (sensor points in predicted boxes): without it the strongest feature is missing; the core can be built and tested before.
- **Effect on 1v5r:** the number is the loss weight or the ignore decision for pseudo labels (R-7) and the mining rule for label QA (L1). **Export:** none.
- **Cheapest test that can kill it.** AUROC of the raw score alone on the held-out manual clips, by class and range. If it is already near 1 there is nothing to gain; if the small model does not beat it by more than the interval by recording, stop.
- **Experiment.** Arms: raw score / + range and size / + lidar points / + track features. Metrics: AUROC, and a calibration table (10 bins: mean predicted against share true). Human check, after: 100 boxes with the lowest confidence and 100 at random; count real label errors. Under twice as many: no use for label QA.

## Prediction (write before the test)
The raw score separates well near and poorly far. Lidar points add the most; track features add for far objects. Calibration of the raw score is poor beyond mid range.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
P1 = the core (fit, predict, AUROC, split). P2 (feature table from the stored predictions): prompt follows when SS-3 is built and T5 is solved. Review by Claude: the statistics of P1 before any number is shown.

```text
ROLE AND GOAL
You build a small, independent Python package that learns, from a table of box features, the probability that a predicted
box is a real object, and measures how well that probability separates true from false boxes. It matters because the
auto-labelling chain needs a trustworthy confidence per label.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md, docs/improvement_plans/configs/gt_lidar_camera/G-9_label_confidence.md,
  modules/sensor_state_project_match/ (copy its package layout), modules/sensor_state/src/sensor_state/questions/stats.py
  (how intervals are drawn by recording; read only, do not import).

FACTS
- No code for this exists. Import only the standard library and numpy.
- Input is plain arrays: X (M, F) float64 features, y (M,) bool, groups (M,) recording keys as str.

TASK
1. modules/label_confidence/pyproject.toml (dependency numpy only), src/label_confidence/__init__.py, version "0.1.0".
2. src/label_confidence/core.py
       @dataclass(frozen=True)
       class Model: names: tuple[str, ...]; mean: np.ndarray; scale: np.ndarray; weights: np.ndarray; bias: float
       def fit(X, y, names, *, l2: float = 1.0, max_iter: int = 100, tol: float = 1e-8) -> Model
           # standardise: mean and std per column (std 0 -> 1); logistic regression with L2 on the weights (not the bias),
           # Newton steps (IRLS) until the largest change is below tol. ValueError: NaN in X, y with one class only,
           # len(names) != F.
       def predict(model, X) -> np.ndarray                 # (M,) probability in [0, 1]
       def auroc(y, p) -> float                            # rank formula with average ranks for ties
       def split_by_group(groups, *, test_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]
           # bool masks (train, test); every recording is wholly on one side; same seed -> same split
       def calibration(y, p, bins: int = 10) -> list[tuple[float, float, int]]   # mean p, share true, count per bin
       def to_dict(model) / from_dict(d)                   # plain JSON types, with "format": 1

TESTS TO WRITE FIRST (tests/test_core.py)
T1 auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
T2 auroc([0, 1], [0.5, 0.5]) == 0.5 ; auroc([0, 1], [0.2, 0.9]) == 1.0 ; auroc([1, 0], [0.2, 0.9]) == 0.0
T3 no information: X = [[0], [0], [1], [1]], y = [0, 1, 0, 1] -> predict gives 0.5 for all four (tolerance 1e-6).
T4 separable: X = [[0], [1], [2], [3]], y = [0, 0, 1, 1], l2 = 1.0 -> weights finite, auroc of predict == 1.0,
   predictions strictly increasing.
T5 constant column: a second column of all 7.0 does not raise and gets weight 0 (tolerance 1e-9).
T6 split: groups = ["a"]*5 + ["b"]*5 + ["c"]*5 + ["d"]*5, test_fraction 0.5, seed 1: no group on both sides, both
   sides non-empty, the same call twice gives equal masks.
T7 round trip: from_dict(to_dict(m)) predicts the same values.
T8 errors: NaN in X; y all True; wrong number of names: ValueError each, the message names the cause.

ACCEPTANCE
- Workspace test command (CHECK FIRST in AGENTS.md): all pass; Ruff clean.
- python -c "import label_confidence, sys; assert 'torch' not in sys.modules and 'sensor_state' not in sys.modules"
- Report: package tree, test output.

DO NOT
- No reading of stores or files beyond the model JSON, no feature extraction, no plots, no new dependency (no scikit-learn
  without the owner's decision). No real data or names in tests. Nothing may ever be fitted on the 340 TEST sequences.

STOP AND ASK WHEN
- T1 to T4 cannot be met exactly as written (do not change expected values; send your calculation); a test fails twice;
  a file outside modules/label_confidence/ is needed.
```

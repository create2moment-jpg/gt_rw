# Error budget: what costs the most points

Applies to: all configs. Status: **designed, oracle table not built**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

**The measurement (one night, existing tools):** release checkpoint, 340 TEST sequences, predictions saved at the lowest score the saver allows,
scene facts read-only. Then `why` (one cause per miss and per false box) and `weakspots`, each split by: FC1 sector / radar-only sector, range band,
class, manual / auto labels. Everything with intervals by sequence, find half / confirm half as the module already does.

**The one addition worth building: an oracle table (what-if on stored predictions).** For each error type, repair it perfectly and recompute F1 and
mAP: (a) snap paired-but-too-far boxes onto their label, (b) correct the class, (c) lift below-score pairs over the limit, (d) delete duplicates,
(e) delete false boxes with no label near, (f) drop labels with no sensor support, (g) forgive boxes in ignore regions. This is the method of TIDE
(Bolya et al., ECCV 2020, from memory). It turns "share of errors" into "score points this lever can reach at most", which is what ranks levers.
I found no such code in the module (grep for oracle / what-if / counterfactual: no hit). It is pure arithmetic on stored tables: no GPU.

**Decision rule** (corrected 2026-12-28). A perfect repair can almost only help, so "the interval excludes zero" decides nothing. An error
is a candidate when it is among the two largest in at least 95 % of the draws of sequences (`top2_share`); otherwise the table says "not
separated". Below 20 sequences: counts only. Design: [designs/SS-4](designs/SS-4_error_budget_table.md).

| Largest material oracle gain | Meaning | Next lever |
|---|---|---|
| (g) ignore regions, or large gap between rules | the ruler, not the model | freeze the ruler (D0) with the owner; no model work yet |
| (f) labels without sensor support | impossible targets | R-2, then L2 |
| (a) too far off, mostly radial, growing with range | localisation | R-4; and ask whether 1 m absolute is the right ruler at that range |
| (a) too far off, large vehicles, along the body | box centre vs radar reflection point | size-aware matching for the ruler; SCN-18; multi-point sampling later |
| (b) wrong class | classifier or subclass mapping | class-confusion matrix first (`SD/metrics/class_confusion_metric.py` exists); R-6 |
| (c) below score, object otherwise found | calibration and score | R-5 EMA, the existing quality head (OPP-15), label noise near these objects |
| (d) duplicates | suppression | R-6 post-processing what-if, then OPP-16 |
| (e) false boxes, nothing near, **with** sensor points inside the box | unlabelled real objects | label QA L1; not a model fault |
| (e) false boxes, nothing near, **no** points inside | hallucination or clutter | split by sector: FC1 = camera-driven (spray thread MI-02), radar-only = clutter (W37 / W47-R after R0) |
| misses with sensor support, nothing predicted near, first second of a track | pick-up delay | track thresholds replay; rate question |
| misses with sensor support, nothing predicted near, steady state | recall of queries | radar-query count and suppression radius (SCN-06), anchors |
| nothing material; errors spread evenly | no single lever | R-5 and R-3 as general hygiene; reconsider the data side (L3) |

**Data missing in the sensor state for this table**

| Missing | Why it is needed | Cost |
|---|---|---|
| **Sensor points inside predicted boxes** (radar and reference lidar) | separates "unlabelled real object" from hallucination; `SS/metrics/why_causes.py:77-88` says the boxes carry none today | CPU only, same code as the label facts, on predictions |
| **Query origin per prediction** (learned / radar / memory) and track age | cause "query init" vs "temporal"; the saver writes only the track number (`xtorch_extensions/.../bbox3d_prediction_saver.py:444-468`) | needs a change set to the saver or a capture on a subset; do it on a subset first |
| **Ignore regions as a match input** | rule (g); the matcher has the `absorbed` field but the only matcher leaves it empty | a new matcher version: design here, it changes numbers |
| **Predictions below 0.05 and one known box cap** | exact parity with project mAP | config; decide whether parity at mAP level is needed at all |
| **GT-model predictions on the same sequences** | L1 and the radar-vs-lidar comparison | T5 |
| **The frame rate of the evaluated sequences**, as a recorded run fact | point 8 of the brainstorm of 2026-12-28 | trivial once known |
| Seed noise of the baseline (two more baseline trainings) | no retrain delta can be believed without it; the bootstrap covers data noise only | L, owner decision |

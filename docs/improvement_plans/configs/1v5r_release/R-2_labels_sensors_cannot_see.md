# R-2 Sensor-visibility of labels: measure, then ignore instead of train

Status and result: [README.md](README.md) of this folder. Class: label quality + evaluation; S to measure, M to fix; certainty: medium-high.

## Plan
- **Mechanism:** a label with no radar point, outside or hidden in FC1, is a positive the model cannot derive from its input. Training on it teaches
  either guessing from context (false boxes) or lower scores everywhere. Evaluation counts it as a miss, so recall has a ceiling below 1.
- **Evidence:** no sensor-support test in the fusion GT path (`SD/gt_builder.py`, `SD/gt_filter.py`; grep-level); radar dropout shows the team already
  met the problem and solved it for one case only, by deletion (`SD/head.py:825-826`).
- **Fix shape:** turn unsupported labels into **ignore** boxes for training (never delete: F-64 shows why) and report metrics in two strata
  ("supported by the release sensors" / "not supported"). Needs radar points per label at training time: a loader-side attribute, export-neutral.
- **Retrain:** yes for the gain, no for the measurement. **QNN risk:** none (labels only).
- **Kill experiment (S):** share of misses whose cause area is "sensor" in `why` (fewer than `radar_min_points` and not visible in FC1), with the
  interval by sequence. A small share kills the idea.
- **Prediction:** "the share is larger in the radar-only sector and beyond the camera range than in FC1 near range".
- **Risk:** the facts come from lidar-labelled boxes and the *reference* radar; a stationary object with zero radar points may still be visible to
  the camera. Use radar AND camera, never radar alone. Do not let the ignore rule eat real AEB targets (stopped vehicle in lane): control set of `05_study_protocol.md`.
- **GT model:** not applicable as a training change; the same strata make GT-vs-release comparisons fair.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **Evidence status.** No controlled study was found for the training effect: it stays a hypothesis. For evaluation there is a precedent [read in a paper by the study]: nuScenes removes labels without any lidar or radar point ([rules](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md)).
- **The tool exists.** The ignore path of the loss (`FusionHeadLoss._calculate_ignore_mask`, `SD/fusion_head_loss.py:554-671`, applied at `:741-742`) is what the fix needs. It is not applied to denoising queries (F-23): repair that first or the two signals contradict each other.
- **Order.** R-2 comes before any lever that adds positives (R-7, one-to-many): more positives on labels the sensors cannot see repeat the error.
- **Prediction, added:** after the fix, the count of false boxes with no sensor point inside falls; recall on supported labels does not fall.

### Prompt for Copilot (Terra)
Measurement: card C4 (exists). Fix: prompt follows when the error table selects this plan.

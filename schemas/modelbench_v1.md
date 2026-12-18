# Model benchmark schemas and metric definitions (v1)

Code: `backend/gtdebug_backend/modelbench/`. Design: `docs/architecture/MODELBENCH_DESIGN.md`. How to use:
`features/modelbench.md`. Scope: the offline GT model against outside models.

| Schema | Version | File | In git |
|---|---|---|---|
| `gtbench.predictions` | 1.0.0 | JSONL, one per model and contract | no |
| `gtbench.protocol` | - | `config/modelbench/protocol_*.toml` | yes |
| `gtbench.contract` | 1.0.0 | `config/modelbench/contracts/<name>.json` (no real data: counts and hashes) | yes |
| `gtbench.result` | 1.0.0 | `artifacts/modelbench/results/<contract>/<model>/<id>.json` | no |

A major version bump means old readers refuse; a minor bump only adds optional fields.

## Predictions (`gtbench.predictions`)

Line 1:

```json
{"schema": "gtbench.predictions", "version": "1.0.0", "model_id": "<registry id>", "contract": "<name>",
 "frame": "ego_current", "producer": {"repo": null, "commit": null, "checkpoint_sha256": null, "env_digest": null}}
```

Then one line per frame:

```json
{"seq_id": "...", "index": 0, "timestamp_ns": 0, "detections": [
  {"cls_name": "...", "score": 0.9, "center": [x, y, z], "size": [l, w, h], "yaw": 0.0,
   "velocity": [vx, vy], "track_id": 3}]}
```

`velocity` and `track_id` are optional. Convention as in `schemas/README.md`: ego frame of the current frame, x
forward, y left, z up, metres; yaw about +z in radians; `center` is the **geometric** centre. Class names, not
indices: a plugin maps its classes with the registry `class_map` before writing. `id_<k>` placeholders are not
classes: neither a predictions file nor a `class_map` may use them. A line may not exceed 8 MiB of characters.

**Velocity** is the object's velocity **over ground** (absolute, not relative to the ego vehicle), expressed in the
axes of the current ego frame, m/s. Verified in the reference: the memory moves a token by the ego motion, only
rotates its velocity, and then adds `velocity * dt` (`SD/fusion_head.py:1562-1563`; `SD/memory_manager.py:446`
"absolute velocity in current coordinate system"). That the label velocity has the same meaning follows from the head
being trained on it **(inference)**. A model with ego-relative or global-axes velocity must convert it.

Errors: bad header, invalid JSON, wrong types, non-finite value, size <= 0, score outside [0, 1], unknown class,
frame not in the contract, `timestamp_ns` different from the GT, duplicate frame. A missing frame is an error
unless `--allow-partial` (flag `partial_coverage`); a frame without detections is a line with an empty list.

Our own model needs no file: `eval --run` reads the bundle's `detections` (a test proves both paths give the same
numbers).

## Protocol

Every key is required and part of the protocol sha; the contract embeds the protocol and evaluation uses that copy.

| Key | `protocol_v1` | `protocol_m0` (mimics the reference metric) |
|---|---|---|
| `top_k` (per frame, all classes) | 256 (our captures hold 256) | 256 |
| `score_floor` (applied after top-K) | 5e-5 | 5e-5 |
| `operating_score` | 0.3 | 0.3 |
| `ignore_policy` | `neutral` | `fp` |
| `tied_scores` | `grouped`: one curve point per distinct score | `ordered`: later frames and boxes first |
| `[subclass_parents]` | `id_5..id_8` = LargeVehicle, `id_9..id_11` = RidableVehicle | same |
| `match_distances_m` / `tp_error_distance_m` | 0.5, 1, 2, 4 / 2 | same |
| `min_recall` / `min_precision` | 0.1 / 0.1 | same |
| `[range]` | `bev_box` (contract `bev_range`) | `radial`, `r_max_m = 192` |
| `radial_bins_m` | 0, 20, 40, 60, 80, 100, 120, 150, 192 | same |

`operating_score = 0.3` is the reference's evaluation working point, not a decided label-emission threshold: set the
value used to emit labels and freeze a new contract.

## Metrics

- **Pool:** per frame, top-K by score, then the floor. Counts of both cuts and the largest number of detections in a
  frame are in `coverage`; if that is below `top_k` the result is flagged `pool_below_top_k` (a model that hands over
  fewer boxes than another is visible).
- **Tied scores:** with `grouped`, precision, recall and the running TP errors exist only at the end of each group of
  equal scores, so frame names and box order cannot change a curve. Greedy matching of tied boxes inside one frame
  still takes them in content order. `coverage.tied_score_share` is the share of scored detections whose score occurs
  more than once in their class.
- **Subclass labels:** the capture names label ids without a class `id_<k>`. They are never scored classes. As in the
  reference metric (`SUBCLASS_TO_PARENT_MAPPING` in `dyo_label_utils.py`), GT and predictions with a subclass id in
  `[subclass_parents]` count as the parent class; other `id_<k>` labels are not scored. Both are counted in
  `coverage.subclass_*` and flagged `subclass_labels`.
- **Range** by box centre on GT and predictions. `bev_box`: inside x and y limits (inclusive); `radial`:
  `r < r_max`. Ignore boxes are areas and are never range-filtered.
- **Matching:** per class, `matching.match_frame`: greedy by descending score, nearest free GT by BEV centre
  distance, true positive if distance < threshold (strict). Ignore GT is never matched.
- **Ignore:** `neutral` drops an unmatched prediction whose centre lies in an ignore box; `fp` counts it.
- **AP:** cumulative precision / recall over all frames in score order, precision interpolated on 101 recall points
  (0 beyond the maximum recall), mean of `max(P - 0.1, 0) / 0.9` over indices 11..100.
- **TP errors** at 2 m: ATE (BEV L2, m), ASE (1 - aligned 3D IoU), AOE (|wrapped yaw difference|, rad), AVE
  (velocity L2, m/s). Running mean over true positives in score order (pairs without a velocity on either side are
  skipped), resampled on the **confidence** curve, averaged from recall index 11 to the maximum-recall index; 1.0 if
  that index is below 11, there is no true positive, or no pair is measurable.
- **mAP / mean errors:** class values averaged. A class without GT counts as AP 0 and errors 1 in the overall
  numbers (flag `classes_without_gt`); in range bins it is null and left out.
- **`nds_ws`** = (5 mAP + sum of (1 - min(1, e)) over the 4 errors) / 9; a null error leaves sum and denominator.
  It is not the nuScenes NDS. **`nds_ws_no_ave`** is the same without the velocity term (denominator 8).
- **Velocity availability:** velocity is scored only if every pooled detection has one and not all are exactly
  `[0, 0]`. A bundle cannot say whether a model predicts velocity: the capture adapter (`convert.py`) and the bundle
  reader (`store.py`) write `[0, 0]` for none, so the same rule is applied to bundles and predictions files.
  Otherwise: flag `velocity_unavailable`, AVE and `nds_ws` null, and a report league containing such a model shows
  `nds_ws_no_ave` for every model.
- **GT velocity:** the reference loader writes zeros for a label without motion GT (`bev_box3d_loader.py:425-443`),
  and a model capture stores them as velocities, so AVE compares against zero there, as the reference metric does. A
  `loomy_direct` export omits them instead (pairs skipped).
- **Operating point** (labels as they would be emitted, `score >= operating_score`): per class, per match distance
  and per range bin: tp, fp, fn, precision, recall, F1, and the plain mean TP errors at 2 m. `all classes` pools the
  counts and matched pairs. Precision is null without predictions, recall null without GT, F1 null without both.
- **Range bins** `[lo, hi)` (radial) filter GT and predictions **before** matching, so a prediction cannot match a
  label across a bin edge; counts of the bins need not add up to the overall ones. In `bev_box` mode, boxes in the
  corners beyond 192 m are in the overall numbers but in no bin.

### Checked against the reference

AP, TP errors and matching follow `SD/metrics/detection_matcher.py` (`_match_boxes`, `_calculate_metrics`,
`_calculate_global_metrics`) and `detection_metric.py` (`_compute_detection_metrics`). `calc_ap`, `calc_tp`,
`cummean` and the `detection_cvpr_2019` constants come from the nuScenes devkit, which is not on the development
machine: they are reimplemented from its published definition **(inference until phase P1 / P2 compare numbers)**.

| Topic | Reference | Here |
|---|---|---|
| Tied scores | reversed order of data loading | `grouped` (v1): one point per score; `ordered` (m0): reversed (sequence, frame) and input order, not the loader's round-robin order |
| Precision of inputs | float32 | float64 |
| Ignore regions | FP for GT; its optional filter drops predictions before matching | policy above, applied after matching |
| Range | radial per class (192 m for all GT classes) | protocol `[range]` |
| Predictions per frame | 256 (head decoder) | protocol `top_k` (256) |
| Subclasses | mapped to parents | same, through `[subclass_parents]`. The global default is `predict_subclasses=True` (`TC/:73`); the GT config sets it to False (`GT/model.py:300,317`) |
| Subsets (`alliance...`) | split by label identifier | the contract's bundle is the population |
| Extra errors (acceleration, motion state, lights) | reported | not reported |
| Range bins, operating point | 2D histograms at a 0.3 working point (`score >`) | tables above (`score >=`) |

## Contract

`gt_source` (run id, source kind, config, task, split, split shas, schema version, bundle content sha), `classes`
(verbatim), `eval_classes` (without `id_<k>` placeholders that have no GT), `bev_range` (from the manifest, written
by the capture from the model), `frame_convention`, `frames` (count, sha over sorted seq / index / timestamp),
`gt_sha256`, `protocol_file`, `protocol`, `protocol_sha256`, `reference` (commit read from `.git` files, watched file
hashes from `watch.toml`), `supersedes`, `acknowledgements`.

`gt_sha256` covers per frame the GT boxes (ignore flag, class name, centre, size, yaw, velocity), not ids, ego pose,
calibration or sensor tensors, so re-capturing our model with other options is not drift.

The contract sha covers everything except `acknowledgements`. `check` reports: watched reference files (changed or
missing), the protocol file, and with a bundle: task, split, split shas, schema major, classes, range, frames, GT.
`config_name` is recorded (contract and result) but **not** compared: variants under test have their own config
names and are comparable when frames, labels, classes and range are equal.

## Result

`contract` (name, sha), `protocol_sha256`, `evaluator_version`, `source_sha256` (the modules and functions that
affect numbers), `reference` (path and commit used for the drift check), `model` (id, kind, status, registry entry
sha, sensors, causal, uses_future_frames, train_data), `input` (predictions file sha; or bundle content sha with
config name, checkpoint, reference baseline and capture code fingerprints), `producer`, `workspace_commit`,
`coverage`, `flags` (`drift`, `partial_coverage`, `velocity_unavailable`, `pool_below_top_k`, `subclass_labels`,
`classes_without_gt`), `drift` (the differences), `metrics`:

A report ranks only results with the current contract sha, evaluator version and `source_sha256`; per model the
newest one without `drift` and `partial_coverage`. Flagged results are listed apart as not comparable, and a ranked row whose model has a newer flagged run says so.
The report shows each result's checkpoint sha (first 12 characters) and warns when two ranked models share config
and checkpoint.

`eval --run` is for registry kind `ours`; `paper_only` models cannot be scored.

```
metrics.all | metrics.bins[i] (+ range_m)
  num_gt, mAP, nds_ws, nds_ws_no_ave, tp_errors{ate, ase, aoe, ave}
  classes.<name>: num_gt, num_pred, ap{"0.5","1","2","4"}, mean_ap, tp_errors, velocity_pairs,
                  operating{by_distance{d: tp, fp, fn, precision, recall, f1}, tp_errors}
  operating: score, by_distance, tp_errors            (all classes pooled)
```

## Registry (`config/modelbench/models.toml`)

Per `[[model]]`: `id`, `kind` (`ours` | `external` | `paper_only`), `source_url`, `commit` (40 hex or `unpinned`),
`licence`, `licence_checked`, `weights{url, sha256, licence}`, `sensors`, `causal`, `uses_future_frames`,
`train_data`, `class_map`, `plugin{repo, image_digest}`, `published[{dataset, split, metric, value, source,
retrieved, verified}]`, `last_checked`, `status` (optional text),
`config_name` (optional, kind `ours` only: `eval --run` refuses a capture of another config, or one that names none.
A predictions file carries no config name, so nothing ties `eval --predictions` to it).

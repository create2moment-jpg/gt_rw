# Study A: what we already know, and what data and code allow

Date 2026-12-29. Scope: a completely new offline GT system (camera + lidar + radar, whole recording, any architecture).
Method: reading of the earlier research and of the reference code. Nothing was trained and no project test was run. The only thing executed was a small script that read the point cloud files of the local test sample (two short recordings). That sample proves formats, not statistics.

**Marks:** [code] read in the reference code. [sample] measured on the local test sample. [doc] stated in our documents or by the owner. [inference] my conclusion. [unknown] only the target machine can show it.
**Paths:** `LUA/` = `loomy_usecases/src/loomy_usecases/ada/`, `SG/` = `LUA/datasources/master_table/stream_generators/`, `XC/` = `xtorch_common/src/xtorch_common/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`, `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `SEL` = `MM/scripts/dataset_selection/dyo_offline_team_selection_table_generator.py`. Documents: `GTI/` = `Ground truth Model Improvements/`, `RD` = `ResearchDirections/chapters/`, `WS/` = `GT_Research_Workspace/docs/`.

## 1. The answer on one page

**What the earlier research concludes.** Four sources agree [doc]: the largest gain is expected from using the whole recording and treating the *track*, not the frame, as the unit. Today's model sees one past memory frame, no future and one lidar sweep. All expected effects are hypotheses; no GT metric has been measured yet.

**What the data allows today, without rebuilding anything**
- Five cameras, the reference lidar, ego motion and radar can be loaded in the same sample. A config for this exists and has an integration test [code].
- Whole recordings at about 2.14 Hz, past and future. The data layer can already link a frame to its neighbours; nobody uses it [code].
- Refinement of tracks over a recording: boxes, poses and key-frame point clouds are all there [code].

**What needs a rebuild of the data set**
- *Lidar sweeps between the key frames.* They are removed when the data set is built, not missing at the source. The build reads tables that hold single scans (`SG/sensor.py:1129-1137, 1235-1241`) [code]. Whether they still exist for our recordings is [unknown].
- *Time per lidar point.* The compensated files have a `timestamp` field, but **all points of a scan carry the same value** (30 of 30 scans) [sample]. A loader fix cannot bring the time back; it needs the raw scans.
- *Radar around or after the frame.* The stored radar cloud covers only the 0.6 s before the frame [code, sample].

**What restricts a new design most**
1. 2.14 Hz spacing: at 30 m/s an object moves about 14 m between frames. Association and dense object models suffer; parked objects gain a lot.
2. Labels are about 100k automatic against 7.5k manual sequences. A new model that learns from the automatic labels also learns their systematic errors.
3. Manual labels are the only ruler, and their own error is not measured.
4. Possible time error between label, scan and pose, which would limit every architecture.
5. One A6000 with 48 GB for development.

**Recommendation from the data side** [inference]: decide on the sweep rebuild first, because it changes which architectures are worth designing. Checks T1 to T4 in section 5 are cheap and answer it. A track-level refiner is the one large step that needs neither the rebuild nor a new detector.

## 2. Conclusions of the earlier research

| # | Conclusion | Source | Valid under full freedom? |
|---|---|---|---|
| 1 | A causal, short-memory, one-sweep model for an offline task is the main suspected limit (A1) | `GTI/01_baseline/BOTTLENECK_ANALYSIS.md:40` | **Yes, stronger.** The limit can now be removed instead of softened |
| 2 | Weak localisation: one sampling step, no refinement (A3) | same file | Yes. A second stage or track refiner also answers it |
| 3 | Weak camera branch: small backbone, few channels, no 2D supervision (A4) | same file | Yes. Large pretrained backbones are now allowed |
| 4 | Automatic labels are noisy and dominate training (A6) | same file; RD ch. 3 | Yes, and it is independent of the architecture |
| 5 | The model is undertrained (A7) | `BOTTLENECK_ANALYSIS.md:46` | Yes. A larger model makes this worse on one GPU |
| 6 | Order of detector work: multi-sweep, iterative decoder, data-dependent queries, camera, symmetric window | `GTI/02_ideas/`, DEC-004 | The order was made for "detector only". It must be ranked again |
| 7 | Offline second stage: both directions, smoothing, one size per track, merging of duplicates (GTI-17) | `GTI/02_ideas/LITERATURE_MAP_2026-12.md:34` | **Yes, back in scope** |
| 8 | Agenda: scorecard, offboard stage, calibration, ensembles, bidirectional time, lidar sweeps, self-training | RD appendix A | Yes. The scorecard still comes first |
| 9 | The hub is an offline teacher (ensemble + tracks + backward pass), filtered by calibrated confidence | RD appendix A | Yes. Closest existing sketch of a target system |
| 10 | Pipeline: poses, detect, track, refine, check. Never end a track; one size per object; anchor on the nearest corner | Owner's survey page | Yes. The page says itself that the combination is untested as a whole |
| 11 | 3 to 5 sweeps, not many: more saturates or smears | `WS/improvement_plans/literature/verdict.md:46` | Yes for plain stacking. Not a limit for methods that model object motion |
| 12 | Future frames help cameras much more than lidar | `WS/improvement_plans/literature/gt_lidar_camera.md:170` | Yes. It favours future context in refinement over a very long lidar detector window |
| 13 | No separate models for parked and moving objects | survey page, literature study | Yes for the model. Separate *sampling* for the two remains reasonable |
| 14 | A small model after the fact can score label confidence per box and track (G-9) | `verdict.md:43` | Yes. It fits every architecture |
| 15 | Automatic labels cannot judge the system; manual ones must | literature study G-2 | Yes, fixed rule of the brief |
| 16 | Published human-versus-human agreement is well below 100 % at strict overlap, on five sequences only | `gt_lidar_camera.md:306` | Direction only. We need our own number |
| 17 | Foundation4D-style camera branch: code ready, untrained | `MM/foundation4d/README.md` | Yes. The offline temporal window is still missing there |

## 3. Rejected only because of a limit that is now lifted

| Idea | Old reason | Limit lifted | What still speaks against it |
|---|---|---|---|
| Offline second stage, oracle tracking test (GTI-17, D6) | DEC-004: detector only | scope | Nothing. The oracle test shows how much tracking can give at all |
| Longer or two-sided memory | "a higher value breaks onnx" (`GT/model.py:220`) | export | Memory and training time |
| Attention over the whole window (Foundation4D style) | no budget for backbone and time | architecture, latency | Real compute; licence of the weights |
| Sparse, height-aware or long-range 3D lidar backbone | full rewrite, export risk | export | New dependency with own GPU operators |
| Dense BEV fusion of camera and lidar | temporal memory would need a rebuild | architecture | Memory at 2304 x 768 cells |
| Radar in the GT model (OPP-32, C-11) | "lidar dominates", low value | sensors | Value unproven. Best suspected use: velocity, long range, bad weather |
| Past *and* future radar window | latency | latency | Needs a rebuild of the radar samples |
| Second detector pass that sees tracks and future (sandwich) | changes the export graph | export | Complexity |
| Occupancy or reconstruction as extra training signal | small gain, high cost | cost rule | Occupancy labels are not in the GT data set (section 4.3) |
| Long object history as extra points | not tested, tracker needed | scope | Errors of the tracker feed back into the detector |
| Learned track refiner (G-10) | waits for G-3 and a count of manual tracks | scope | The count is still open (T8) |
| Ensemble of different detectors | run time, one model only | latency | Several trainings on one GPU |

**Rejected for other reasons; stays rejected:** test-time flips on a model trained without flips; plain stacking of many sweeps; more identity loss inside the detector; open-vocabulary models as the *main* labeller (as an extra vote for missed objects they are open).

## 4. Data facts

### 4.1 Sensors in the GT data set
Definition: `LUA/task_stream_specs.py:307-328` [code].

| Stream | Status | Rate in the data set | Notes |
|---|---|---|---|
| Front camera: wide view + three trifocal views | required | key frames | matched to the target within 11 ms (`SG/sensor.py:938-955`) |
| Four surround cameras | required | key frames | same |
| Reference lidar, ego-motion compensated | required | key frames | compensated to the image centre; accepted 0 to 20 ms after the camera time (`SG/sensor.py:1235-1241`) |
| GT odometry | required | key frames, interpolated (`LUA/processors/odometry_processor.py:140,170`) | the stream also keeps the full trajectory (`LUA/schema/streams/ground_truth_odometry.py`) |
| Combined radar cloud | **optional** | key frames | one cloud per frame, 0.6 s of history |
| Reference lidar, raw | **optional** | key frames, within 60 ms (`SG/sensor.py:1129-1137`) | not compensated; no loader entry |
| Long-range lidar front and rear | **optional** | key frames | front has a loader (`XC/datasets/loomy/config/input.py:487-497`), rear has none |
| Vehicle odometry | optional | key frames | second pose source, useful to check poses |
| Rear wide camera, two side cameras | **optional** | key frames | loaders exist |

- Key frames: interval 14 of a 30 Hz stream, 2.14 Hz, for automatic and manual sequences (`SEL:353-369, 1246-1253`) [code]. About 467 ms was observed [doc, DD-01]. With 30 s per sequence this gives about 64 frames [inference].
- **"Optional" means present where the recording has it.** The share of recordings with radar, raw lidar, long-range lidar and extra cameras is [unknown], check T5.

### 4.2 Point clouds
| Fact | Evidence |
|---|---|
| Lidar fields: x, y, z, intensity, timestamp. About 250k points per scan in one recording, 350k to 380k in the other; cap 460,800 | [sample], `XC/datasets/alliance/definitions.py:32` |
| **The lidar `timestamp` has one single value per scan**, in 30 of 30 scans. Azimuth-dependent time errors cannot be corrected from these files | [sample] |
| The loader ignores `timestamp` and fills `delta_t` with a NaN that is cast to an integer type, probably 0 | `XC/datasets/alliance/loader/lidar.py`; WS F-58 [code, inference] |
| The build prefers scans of compensation type "dynamic" over "static" (`SG/sensor.py:1265-1283`). The source table also has columns for a velocity file, a trace file and the source scans (`LUA/datasources/master_table/schema/alchemy/compensated_pcds_v0.py`) | [code]. If "dynamic" means that *moving objects* are also corrected, part of the smear problem is solved already: [unknown], T3 |
| Raw scans have a start and an end time in the source table (`.../alchemy/lidar_frame_v1.py`) and last about 100 ms | [code]. Time per point in the raw files: [unknown], T2 |
| Our own compensation code uses one time per scan and only ego motion (`LUA/processors/lidar_processor.py:140-265`) | [code]. Written for the raw streams, not for the reference scans above |

### 4.3 Radar with lidar and cameras in one sample
- **Yes, it works today.** `get_run_config_loomy_temporal_5v5r1l_gt` (`GT/model.py:472-492`) loads five camera views, reference lidar and radar together. An integration test exists: `test_integration_loomy_5v5r1l_gt.py` [code]. No measured result was found [doc].
- **Loaded fields:** position, radial velocity over ground, radar cross-section, time offset, sensor id, sensor model (`XC/datasets/alliance/definitions.py:62-68`) [code].
- **In the files but not loaded:** raw radial velocity, signal-to-noise ratio, quality of azimuth, elevation and range/velocity [sample]. They are useful for an offline model that has to separate ghosts from objects [inference].
- **Real time per point.** `delta_t` runs from about -0.59 s to -0.003 s with 54 to 63 distinct values per cloud [sample].
- **Cap problem.** The loader keeps the first 100,000 points in file order (`XC/datasets/alliance/loader/radar.py:154-162`). In the recording with nine radar sensors, 9 of 10 clouds exceed the cap, and in 3 of 10 one sensor disappears completely [sample]. A GT system should raise the cap.
- **A frame without radar.** If radar is an input and nothing else is set, *every* input is required and such frames are rejected (`XC/datasets/loomy/multimodal_dataset.py:1069-1083, 1233-1283`). With a sequence length of 10, a gap also throws away the sequence begun so far (`XE/datasets/loomy/iterator.py:163-189`). If `required_input_data_ids` is set to cameras + lidar (`MM/configs/task.py:35`), the frame passes and radar becomes an empty dummy marked as not valid (`multimodal_dataset.py:156-186`). The GT config does not set it [code].
- **Trap.** The config inherits a radar transform from the release model (`MM/configs/model/release_temporal/model.py:1051`). It keeps only the release radars and masks GT boxes outside their field of view, also in evaluation (`XC/datasets/common/augmenter/radar_fov_transformation.py:278-318`). It must be removed for GT, otherwise "radar on" and "radar off" are judged on different boxes [code, inference].

### 4.4 Labels
| Topic | Fact |
|---|---|
| Boxes | 3D size, pose, class, original class, occlusion, truncation, object id, score, track id per sequence, velocity, acceleration, yaw rate, light status [doc, DD-01] |
| Classes | 5: passenger car, large vehicle, ridable vehicle, pedestrian, animal [doc] |
| Dropped by the loader | score, occlusion, truncation [doc, DD-01]. All three are wanted for noise-aware training |
| Cap | 250 boxes per frame including ignore regions; the surplus vanishes silently (`MM/tasks/sparse_detection/definitions.py:30`, F-98) |
| Manual or automatic | per interval, `task_info`. The loader takes the first interval for the whole recording (F-118) |
| Automatic labels | one container per recording "with data for all frames" (`SG/dyo_autolabel.py:150-157`), then matched to camera times within 11 ms (`LUA/processors/label_processor_dyo.py:314-337`). **They may exist at a higher rate than 2.14 Hz**: [unknown], T6 |
| Manual labels not used | Selection keeps only *sequence* labels of the team "vehicle+vru" with a label rate of exactly 2.14 Hz (`SEL:779-813, 842-849`). Single-frame labels and sequences with another rate are left out. How many: [unknown], T8 |
| Occupancy, lanes | separate tasks with other required streams (occupancy: `LUA/task_stream_specs.py:190-204`), not in the GT data set. They can be joined only for recordings that carry both |
| Amounts | about 100k automatic and 7.5k to 8k manual sequences for training, about 1000 further manual ones for testing [doc, owner]. **No count appears in the code** |
| Mix in training | 5 % manual, 95 % automatic (`GT/model.py:354`) |

### 4.5 Splits, and are test and training apart?
**How the split is defined** [code]
- Train, validation and test are separate usages of the data set `dyo_ground_truth` with own versions (`GT/definitions.py:114-126`; a later one at `:138-149`).
- On top of that a filter keeps manual labels only for TEST, manual + automatic for TRAIN and VALIDATION (`GT/data_filters.py:26-33`). The fine-tune filter uses manual labels for all three (`:35-42`).
- So the test set is "all recordings of usage *test* with manual labels". That these are the about 1000 is plausible but not shown by the code.
- **Validation contains automatic labels**, so it is not a clean set for choosing models. A manual validation part taken from the 7.5k is needed.

**How overlap is excluded** [code]
- The loader and the training config check nothing.
- The selection script does. It removes from the manual training set every sequence that the release data set uses for validation, test or calibration, and those of occupancy, calibration and the test scenarios (`SEL:476-513, 818-823, 920-925`).
- It removes automatic labels whose own usage is *test* (`SEL:1031-1066`). Where a sequence has both label kinds, it keeps the manual one.

**Gaps that remain**
1. The comparison uses only the sequence hash. `drive_hash` is read (`SEL:698`) but never compared. Two 30 s pieces of the same drive can be on both sides [code].
2. For automatic labels, only rows that are both *automatic* and *test* define the removal list. A sequence that is *test* with a manual label and *train* with an automatic label would stay in training [code]. Whether such a row exists: [unknown].
3. The script writes a data set named `dyo_offline_gt` version 1, while the GT config trains on `dyo_ground_truth`. That the same rules built the trained data set is [unknown].
4. The automatic labels came from earlier models. If those were trained on a test recording, there is an indirect leak [inference].
5. Decision thresholds were tuned on TEST in the export step [doc]. For the new system they must come from other data.

The owner states that both were never mixed [doc]. Check T7 confirms it for both training sets and closes gaps 1 and 2.

## 5. Checks for the target machine
Read-only and small. Each ends in a number or a yes/no.

| # | Question | Exact check |
|---|---|---|
| **T1** | Do sweeps between key frames still exist? | For 50 training and 50 test sequences: count rows of `compensated_pcds_v0` (match vehicle and time interval) and of `lidar_frame_v1` (match `split_hash`, reference lidar role). Divide by the duration. About 10 per second means a rebuild is possible. Open one file per table to see that it is still stored |
| **T2** | Does time per point survive in raw scans? | Open 5 raw files. Count the distinct `timestamp` values per scan; compare minimum and maximum with `emitted_at_min` and `emitted_at_max` |
| **T3** | What does "dynamic" compensation do? | Count rows per `compensation_type`. For one time with both types, overlay the points of a fast car. Read the `config` column. Look at what `velocity_file_url` contains |
| **T4** | Real frame spacing | Histogram of the time between neighbouring frames per split; share of gaps above 0.6 s |
| **T5** | Sensor coverage | Per split and label kind: share of recordings whose `streams_info` contains a radar cloud, raw lidar, long-range front or rear, side and rear cameras; share of *frames* with radar inside those recordings |
| **T6** | Rate of the automatic labels | Open 5 label containers, count distinct timestamps, divide by the duration |
| **T7** | Are test and training apart? | Build TEST = usage test with a manual interval. Count it (expected about 1000). Intersect it with TRAIN-manual **and** with TRAIN-auto on (a) `split_hash`, (b) `drive_hash`, (c) vehicle + recording start. All six counts must be 0. For (b) and (c) above 0, also report the smallest time gap |
| **T8** | How much manual data is there really? | Manual sequences, labelled frames per sequence, distinct tracks per class, track length. Also the manual sequences excluded for label rate, label team or label type |
| **T9** | Origin of the automatic labels | For the label version in use: which model made them, and its training list. Intersect that list with TEST |
| **T10** | Radar cap | Share of radar clouds above 100,000 points |

## 6. What limits the quality in the end

These limits come from the data, so no architecture removes them alone. The order is my judgement of likely weight [inference]; the measurements decide.

| # | Limit | What is known | How to measure it | What could move it |
|---|---|---|---|---|
| L1 | **Manual label error**: the ruler itself | Never measured on our data. Published human agreement on five sequences is clearly below 100 % at strict overlap [doc] | Let two people label about 30 stratified clips from scratch, without seeing the model or each other. Score one against the other with *our* metric, per class and range. This is the **human ceiling** | Clear label rules; correct the test set once and freeze it; report the distance to the human ceiling |
| L2 | **Bias from pre-filled labels** | [unknown] whether annotators started from automatic boxes. If so, manual labels favour the old model | Ask the label team. Test: share of manual boxes that equal an automatic box to the centimetre | From-scratch audit subset |
| L3 | **Time offset** between label, scan, image and pose | Loader matches nearest within 50 ms, without correction (F-104). Up to 1.5 m at 30 m/s is estimated for the scan duration (F-157) [doc, unmeasured]. Point time is lost in the files (4.2) | (a) Histograms of label minus lidar, camera and odometry time. (b) For moving cars: along-track distance between box and points, plotted against speed and azimuth. A slope is a time error | Fix it once in the data build. Raw scans if T2 is positive. Otherwise estimate one offset per track |
| L4 | **Pose error** inside a recording | [unknown]. Accumulating points and track refinement both depend on it | Stack the static points of 50 frames around parked cars; measure the edge thickness. Compare both odometry sources | Refine poses by scan alignment before anything else |
| L5 | **Objects with little evidence**: far, hidden, small | GT range reaches 192 m ahead [doc]. Our share of objects without points is [unknown] | Lidar points per manual box, by class and range, for (a) the key frame, (b) five sweeps, (c) the whole track in object coordinates. **The growth from (a) to (c) is the largest gain that time can offer.** Same count for radar | Whole-track evidence, long-range lidar, large camera backbones, radar velocity |
| L6 | **2.14 Hz** | Neighbour frames are about 14 m apart at 30 m/s | Simulate on denser data (T1): tracking with all frames and with every fifth, same detector | Rebuild with sweeps. The output rate can stay at 2 Hz |
| L7 | **Missing sweeps** | Removed at build time (section 1) | T1; then L5 (b) | Rebuild |
| L8 | **Quality of the automatic labels** | About 13 automatic sequences per manual one; score not passed on | Score the automatic labels against manual ones on sequences that have both, by class, range, visibility and speed. Use sequences the label model never saw | New labels from the new system, weights by confidence, more weight on manual data |
| L9 | **Amount of manual data** | 7.5k sequences are large for a refiner, thin for rare classes [inference]; numbers by T8 | Learning curve: train on 25, 50 and 100 % of the manual data, several seeds. Flat means more labels do not help | Choose new clips where models disagree. Use the excluded manual data (4.4) |
| L10 | **Class meaning and ignore rules** | Class mapping differs between sources; ignore regions can be cut by the box cap | Confusion between two human passes (from L1); count frames above 250 boxes | Raise the cap, write one label guide |

**Reading them together** [inference]
- L1 gives the ceiling of the *measurement*. Above it, a better system can look worse. Until it is known, "state of the art" cannot be shown on our data.
- L3 and L4 set the ceiling for position accuracy at speed.
- L5 sets the ceiling for recall. Objects that no sensor sees in *any* frame cannot be labelled. Objects seen clearly in *some* frames can be labelled in all of them: this is where an offline system can beat a human who works frame by frame.
- **Split of the remaining error:** give the system perfect detections, perfect association and perfect box sizes, one after the other. The gain of each step shows which part of the pipeline deserves the new architecture (old test D6, extended).

## 7. Reusable blocks

Maturity: **A** in use in trained configs, **B** code with tests but no known GT result, **C** useful as a pattern only.

| Block | Where | Maturity | Use in a new system |
|---|---|---|---|
| Data layer, filters, weighted mix of manual and automatic | `XC/datasets/loomy/`, `GT/data_filters.py` | A | keep; extend with windows |
| Current GT model (query detector) | `GT/` | A | baseline, member of an ensemble, first proposals |
| Lidar encoder (pillars + U-Net) | `MM/components/lidar/lidar_encoder.py`, `lidar_unet.py` | A | baseline |
| Deeper pillar encoder with feature pyramid | `MM/components/lidar/deep_lidar_encoder.py` | B | cheap stronger lidar branch. Not sparse 3D, no height |
| Radar encoders | `MM/components/radar/` | A for the release model | radar branch |
| Dense BEV box head, near a centre-based detector | `MM/tasks/box3d/head.py` | B for GT | second, *different* detector for an ensemble |
| Large camera backbone (DINOv2 with registers) + cross-camera attention + lidar depth prior | `MM/foundation4d/` | B. Its README: nothing trained, no KPI | camera branch, features for a refiner. DINOv2 weights Apache-2.0; the open VGGT weights are non-commercial, the commercial ones gated (README) |
| Occupancy heads, coarse and refined | `MM/tasks/occupancy/` | A for occupancy, C for GT | auxiliary task, only where labels can be joined |
| Dense BEV memory with ego compensation | `MM/components/bev_temporal_aggregator.py` | B for GT | pattern for multi-frame features |
| Training over sequences with a carried state | `xtorch/src/xtorch/training/temporal_training_module.py:126-270` | A | causal only. A window model needs its own step |
| Neighbour access for frames | `loomy/src/loomy/core/frame_sequence.py:77-95` | C: no use outside tests | base for windows |
| Tracking metrics (HOTA, MOT) | `XE/metrics/tracking/` | B | scorecard |
| Track consistency evaluation | `evil/src/evil/components/evaluation/evaluations/bb/trackAttributeConsistency.py` | B | smoothness of tracks |
| Box exporter with labels and predictions | `XE/callbacks/savers/bbox3d_prediction_saver.py` | B | input of a refiner. Default score threshold is 0.3 (`:70`): lower it, a refiner needs weak detections too |
| Entropy heads for choosing data | `MM/tasks/active_learning/head.py` | B | choosing new clips |
| Self-supervised training | `xtorch_usecases/src/xtorch_usecases/ics/hod/training_ssl.py` | C: another use case, own data | pattern only |
| 2D tracker, small recurrent model on tracks | `xtorch/.../object_detection/tracker2d.py`, `xtorch_usecases/.../light_rnn/` | C: traffic lights | pattern for "train on tracks" |

**Not in the code base** (searched by name and keyword, `tmp/` excluded): 3D tracker with forward and backward pass, Kalman filter or smoother, track refiner, box fusion of several models, knowledge distillation, sparse 3D convolution detector, scan alignment or pose refinement, multi-sweep lidar loading, automatic label scoring. The owner's own tracker [doc] lives elsewhere; its code and settings are needed for any comparison.

## 8. Gaps for a new system

| # | Gap | What must change | Size |
|---|---|---|---|
| G1 | **Window of past and future frames** | (1) Handlers read only the current frame (`multimodal_dataset.py:660-715`). They must collect frames from -K to +K, with pose and time for each. (2) Loaders and collation must carry a time dimension with validity. (3) Edge rule at the start and end of a recording. (4) Loss on the centre frame or on all frames | M |
| G2 | **Whole recordings** | For evaluation this exists: `MAX_POSSIBLE_SEQUENCE_LENGTH` (`GT/model.py:337-351`). For training, do not push whole recordings through the encoder. Cache per-frame features or detections on disk and train the second stage on tracks | M |
| G3 | **Sweeps and point time** | Rebuild the data set: keep all scans around each key frame, keep raw time per point, one pose per scan. Then load with a signed time offset and make the time range of the voxelizer a parameter (`GTI/02_ideas/MULTI_SWEEP_SCOPING.md`) | L; needs the data team and storage |
| G4 | **Track-level data set** | New artefact, one record per track: boxes over time, points in object coordinates, poses, image crops or features, radar points, matched manual track. Exists nowhere | M; **independent of G3** |
| G5 | **Refiner, smoother, track scoring** | New package, runs on stored detections, no import of the training stack | M |
| G6 | **Radar for GT** | Mark radar as optional input, remove the inherited transform, raise the cap, load the quality fields; later a two-sided window from the raw radar | S, later M |
| G7 | **Scorecard on manual labels** | Whole chain: raw detector, after tracker, final. By class, range, visibility, speed. Uncertainty by resampling whole recordings | M; **first** |
| G8 | **Clean selection set** | Manual validation part, apart from TEST by drive | S |
| G9 | **Compute** | Today's model is estimated at 60 to 80 GB in training at batch 6 [doc], more than one A6000. Large backbones need frozen features, small batches, checkpointing or larger machines. Second-stage training on tracks fits easily [inference] | planning |

**Order that keeps every step useful alone** [inference]: T1 to T7, then G7 + G8, then G4 + G5 on today's detections. In parallel decide G3. Only then the large detector (G1, G6), because the scorecard and T1 decide whether it should be built for 2 Hz or for sweeps.

## 9. Contradictions between the sources

| # | Statement A | Statement B | Status |
|---|---|---|---|
| 1 | "Point time exists in the files, only the loader drops it" (DD-01) | "Unknown in the raw data" (G-1) | **Resolved for compensated files:** the field exists but is constant per scan [sample]. Raw files: T2 |
| 2 | "Sweeps are absent" | "10 Hz lidar" | **Both can be true:** removed from the data set [code]; the source tables hold single scans, their rate for our recordings is open (T1) |
| 3 | `delta_t` is NaN and removes all lidar points (F-58) | it becomes 0 (DD-01) | B very likely, intensity is an integer type in all 30 scans [sample]. One runtime check remains |
| 4 | About half of the manual sets overlap training data (`gt_lidar_camera.md:283`, from documentation) | Never mixed (owner) | Script supports B by sequence, not by drive. T7 decides |
| 5 | 8.5k manual sequences | 7.5k to 8k + about 1000 | Probably the sum [inference] |
| 6 | Manual share 0.05 (`GT/model.py:354`) | 0.1 (owner's notes) | Ask which run used which |
| 7 | A forward and backward tracker runs (owner) | None in the checkout | Lives elsewhere |
| 8 | TEST is untouched | Export thresholds tuned on TEST | TEST was used for one choice. Do not repeat it |
| 9 | Test-time flips recommended (RD ch. 0 and 11) | Rejected (verdict) | B holds until a model is trained with flips |
| 10 | Separate static and moving branches (RD ch. 7) | No gain (survey, literature) | B, evidence from one method |
| 11 | Radar has low value for GT (OPP-32) | Allowed now (owner) | Open. Measure radar on and off, same sequences and same boxes (trap in 4.3) |
| 12 | Memory above one frame is impossible | | It was only an export limit. Lifted |
| 13 | Future context as main argument (Foundation4D, camera only) | Small gain for lidar | Different sensors. Do not transfer the camera number |
| 14 | Frame spacing from a step size of 20 (RD) | From interval 14, about 467 ms | B. The step size does not fit the observed spacing |

## 10. What this study does not show
- No statistic about our recordings: the sample has two of them.
- No statement about how large any gain would be.
- Whether the source tables still hold files for the 100k recordings (T1).
- Items marked [doc] were taken over from our documents and not checked again in the code.

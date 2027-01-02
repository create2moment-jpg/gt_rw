# Feature catalogue

What the GT Research Workspace can do for you, and where to read how. One page per feature.

**Status source of truth:** `roadmap/README.md`. The marks below are a snapshot (2026-11-29); if they disagree with the roadmap, the roadmap wins.

**Legend:** ✅ available · 🟡 available with limits (see page) · 🔵 being built · ⬜ planned

## Debugging workbench (browser UI + backend)

| Feature | Answers the question | Status | Page |
|---|---|---|---|
| Workbench basics | How do I start it, pick runs and frames, and navigate fast? | ✅ | [workbench_basics.md](workbench_basics.md) |
| Scorecard | How good is an evaluated model, where is it weak and why, is it better than another one? Report for a colleague or an AI agent | ✅ | [scorecard.md](scorecard.md) |
| Capture overview | How good is this capture overall, per class, and is the confidence calibrated? | ✅ | [run_overview.md](run_overview.md) |
| Detection explorer | What did the model detect in this frame, and which detections are TP, FP or FN? | ✅ | [detection_explorer.md](detection_explorer.md) |
| FP / FN investigation | Why is this a false positive or a miss? What evidence supports each explanation? | ✅ | [fp_fn_investigation.md](fp_fn_investigation.md) |
| Query explorer | Where are the queries, which slots produce detections, and do learned reference points cover the scene? | ✅ | [query_explorer.md](query_explorer.md) |
| Slot-group comparison | How do learned, memory (tracked) and radar queries behave differently? | ✅ | [query_explorer.md](query_explorer.md#slot-group-comparison) |
| Sampling microscope | Where exactly did a query look, in which sensor, at each decoder layer, and how much did each sensor contribute? | ✅ | [sampling_microscope.md](sampling_microscope.md) |
| Self-attention explorer | Which other queries did this query attend to, and do duplicates suppress each other? | ✅ | [self_attention.md](self_attention.md) |
| Tracking analysis | When are tracks born, killed or evicted from memory, and where do ID switches happen? | ✅ | [tracking_analysis.md](tracking_analysis.md) |
| Run comparison | What improved or regressed between two checkpoints or configs on the same frame? | ✅ | [run_comparison.md](run_comparison.md) |
| Investigation sessions | How do I save, reopen and share an investigation? | 🟡 | [sessions_and_export.md](sessions_and_export.md) |
| Config-agnostic runs | Can I use the tool for any reference sparse-detection config (GT, 1v5r, release), not just GT? | ✅ (synthetic; real capture pending) | [config_agnostic_runs.md](config_agnostic_runs.md) |
| AEB simulator (surrogate) | Would an AEB activate on the model's predictions without GT, and which wrong prediction caused it on a known-negative drive? | 🟡 synthetic; real data pending | [aeb_simulator.md](aeb_simulator.md) |
| Sensor data explorer | What did the sensors actually see (raw data, encoder features), and was a missed object even observable? | ⬜ | [sensor_data_explorer.md](sensor_data_explorer.md) |
| FP backtrace | Why is this FP here? 11-link evidence chain (output funnel, query origin and memory history, layer evolution, where it sampled, exact per-sensor contributions and ablations, self-attention, Hungarian cost terms vs the winning slot, sensor points) with ranked contributing factors, measured vs hypothesis | ✅ synthetic (99/99 planted causes recovered); real capture ⛔ B1 | [fp_backtrace.md](fp_backtrace.md) |
| Sparse internals | Hungarian assignment and cost terms, top-k funnel, memory keep and boost, DN replay, logit/contribution distributions per frame and per run | ✅ synthetic; real capture ⛔ B1 | [sparse_internals.md](sparse_internals.md) |
| What-if replay | What happens if I drop a sensor, clear memory, move or inject a query, change top-k / threshold / stride, or block self-attention? Re-run head + diff in milliseconds | ✅ synthetic engine; real model server ⛔ GPU validation (`adapters/live/VALIDATION.md`) | [what_if_replay.md](what_if_replay.md) |
| FP population search | Is this FP one of many? Similar FPs by trace signature, FP clusters, open a cluster as a cohort | ✅ synthetic (cluster purity 1.0 per planted cause) | [fp_population.md](fp_population.md) |
| Trace diff | Why does run B produce this FP and run A not? Evidence chains compared link by link | ✅ synthetic | [trace_diff.md](trace_diff.md) |
| Flight recorder | What happened around the interesting moments of a long or GT-less (1v5r, 15 Hz) run? Triggered windows, event timeline, follow a capture live | ✅ synthetic; real capture ⛔ GPU steps R0-R6 | [flight_recorder.md](flight_recorder.md) |
| Feature patches | What did the query actually see at each sampling point? Camera crops, feature-norm patches, lidar/radar windows per layer | ✅ synthetic; real capture ⛔ GPU steps P0-P5 | [feature_patches.md](feature_patches.md) |
| Sensor player | What exactly is in this frame: every radar/lidar point property, 3D labels, point/box inspection with interpretation hints? Works without GT or model | ✅ (synthetic; real export pending B1) | [sensor_player.md](sensor_player.md) |
| GT quality | Is the ground truth itself right: labels that jump or change, frames and lidar from another moment, and the checks over the training data? | 🟡 built and tested on examples; the 340 sequences and the training data pending | [gt_quality.md](gt_quality.md) |
| Judge label suspicions | How many of the labels a rule suspects are really wrong, and where is a label missing that several models see? One key per case in the Sensor Player, a range after 30 cases, and the wrong ones as a list for the label team | 🟡 built and tested on made-up drives; real recordings pending | [label_review.md](label_review.md) |
| Sensor state | Could the camera see this object and what hides it, which sensors have points on it, in which lane is it, which objects of all recordings share such facts? Stored facts as box colours, facts card and table in the Sensor Player; the original dataset as a read-only run; also as a standalone player (off by default) | 🟡 seen on two real recordings | [sensor_state.md](sensor_state.md) |
| Camera dock | What does the front camera (FC1) show for the frame I am inspecting, on any tab? | ✅ synthetic | [camera_dock.md](camera_dock.md) |
| Reload data and frame snapping | How do I see a new eval without restarting, and why does a URL with a frame the sequence lacks still work? | ✅ synthetic | [reload_and_frame_snapping.md](reload_and_frame_snapping.md) |
| Solution | Which product configuration is active, what is wrong with it, and how do I fix it here? Solution files, plugin switches, settings by plugin with their source, recorded with every run | ✅ synthetic; record in a real capture ⛔ A6000 | [solutions.md](solutions.md) |
| Layouts | How do I show only Run Control, a checkpoint recompute and a few plots to test or share, and the full view to test everything, with my own tab order and panel sizes kept across a pull? Repo and local layouts, a top-bar switcher, draggable dividers (switch `layouts.enabled`, off by default) | ✅ | [layouts.md](layouts.md) |
| Gadgets | How do I keep the camera image, a mini BEV or the frame numbers next to a tab that has none (e.g. the camera next to the reference points)? A right-hand rail per tab, placed in the active layout, with error isolation and the camera dock's pacing (switch `ui.gadgets.enabled`, needs Layouts, off by default) | ✅ | [gadgets.md](gadgets.md) |
| Ref points | Where do the queries sit in the ego frame per slot group (all, learned, tracked, radar), per sequence and over the run? Bird's-eye heatmap with FOV sectors, range / azimuth / z histograms, percentiles, per-sequence outliers, optional score filter (background job, switch `refpoints.enabled`) | ✅ synthetic | [refpoints.md](refpoints.md) |
| Performance report | Where does the time of a night, a rehearsal or a Tune go: the limit in one sentence, the code behind it, what to change next, two runs compared | 🟡 built and tested with examples; the real model on a GPU pending | [performance.md](performance.md) |
| Profiling a capture | Where does a capture's time go (data wait, writing, CPU post-processing, forward), and which file:function should I look at first? One switch (`--profile` / `perf.mode`), an automatic offline report per run, parallel runs merged | 🟡 L0 built, fake-tested; A6000 pending | [profiling.md](profiling.md) |
| Radar attributes | Which radar attributes (incl. capture-only debug fields such as SNR and quality flags) separate water spray and vegetation false positives from real objects, and which belong in a new dataset? Ranking with sequence-bootstrap intervals, distributions, scatter, per-track series, hypothesis presets | 🟡 synthetic; real data pending | [radar_attributes.md](radar_attributes.md) |
| Regression check (negative effects) | Does a variant run B (AEB gate, radar filter, retrained model) hurt anything baseline run A got right? Recall per class x range x static / moving x FOV sector with paired bootstrap intervals, new misses with a control-set pass / fail rule, first-detection delay, false positives, a pass / fail / inconclusive verdict | 🟡 synthetic; real data pending | [negative_effects.md](negative_effects.md) |
| Run difference finder (optional, off by default) | Where do two runs differ most? Ranks the shared frames of run A and run B by how much their detections differ (only in A / only in B / moved / class change), no ground truth needed; click a row to open the frame in Compare. Shows difference, not which run is better | 🟡 synthetic | [run_diff.md](run_diff.md) |
| Model Forensic bridge (optional add-on) | How do I get a run's checkpoint and composed config from Azure ML and into Run Control for a recompute, without a terminal? Uses your own Model Forensic tool as a separate process (hidden when it is not found) | 🟡 fake-tested; a real Azure download pending on the target | [mf_bridge.md](mf_bridge.md) |
| Docs | Where do I read the plans, prompts and feature pages without leaving the workbench? Folder tree, search, links between pages, copy a prompt | ✅ | [docs_viewer.md](docs_viewer.md) |
| Storage (disk space and cleanup) | What uses the disk, and how do I remove old evaluations safely? Runs by part, caches and checkpoints (read-only), pin, move to trash / restore, slim, empty the trash with an explicit confirmation | 🟡 tested on temp folders; real runs folder pending | [storage.md](storage.md) |
| Sensor health + display health | Is every sensor / radar device / camera / ego / GT present and plausible in this frame and across the sequence (dropouts, NaN fields like F-58, offsets, calibration)? Is something missing in the DATA or only not SHOWN? | ✅ | [sensor_health.md](sensor_health.md) |
| Scenarios | How well do up to four models follow the objects of one driving situation: oncoming traffic, while we turn, slow targets? Found, steady, place, heading and false boxes that stay, over bands, with cases from above | 🟡 built and tested on examples; real results pending | [scenarios.md](scenarios.md) |
| Query & cohorts (evidence platform) | How does the model perform on *exactly this population* (e.g. left of ego, < 40 m, in TV FoV), with CIs, model comparison and FP forensics? | ✅ (synthetic) | [query_and_cohorts.md](query_and_cohorts.md) |
| Training & loss | Are the losses balanced? Effective UW weights, shares, equilibrium, schedule, clipping from training logs | ✅ (synthetic logs) | [training_and_loss.md](training_and_loss.md) |
| Head in training | What does the detection head do while it learns? Matching, tracked queries, denoising, sensors, start points, from a short training | 🟡 tested on a CPU with made-up data; first run on the A6000 pending | [training_recorder.md](training_recorder.md) |
| Check checkpoints on unseen recordings | Which saved checkpoint of a training finds more on validation recordings it has not seen, and which differences are larger than chance? | 🟡 tested with a stand-in capture; first run on real checkpoints pending | [check_checkpoints.md](check_checkpoints.md) |
| Is the tracking worth it? | One evaluated run again without tracked queries, with fewer, without the own motion: one table | 🟡 tested without a real checkpoint; first run on the A6000 pending | [head_choices.md](head_choices.md) |
| Insights: studies + local AI assistant | Which deterministic studies flag problems in this run, and what does the local assistant (127.0.0.1:8081) say, with a prompt library? | ✅ (synthetic; mock AI) | [insights_and_ai.md](insights_and_ai.md) |
| Settings | Where do I change a parameter (points drawn, decimation, rectified camera, thresholds, AI endpoint, RAM / disk budgets, port), which layer set it (default, auto hardware, config, user file, env, run), and how do I reset or export it? | ✅ | [settings.md](settings.md) |
| Run Control | Can I start a sensor export, data check or validation from the workbench, follow its progress and log, stop it, and open the result, without a terminal? | ✅ | [run_control.md](run_control.md) |
| Diagnostics | Is everything healthy (backend, extensions, runs, real-data sanity, resources, latency, integrations, guard, this browser)? Self-test, advisories, export for a bug report | ✅ | [diagnostics.md](diagnostics.md) |
| Feature maps | How do the encoder feature-map norms (`fm.*`) look per sensor, inside objects vs background, frame to frame and across scales? | ✅ synthetic; real capture ⛔ B1 | [feature_maps.md](feature_maps.md) |
| Label review | Which GT labels look wrong (duplicates, ghosts with no sensor evidence, class flips, size jumps, track breaks), ranked with evidence and CSV export? | ✅ synthetic; real labels not validated | [label_quality.md](label_quality.md) |
| Denoising explorer | (see backlog) | ⬜ | `roadmap/BACKLOG.md` item 8 |

## Data capture (runs next to the model)

| Feature | Answers the question | Status | Page |
|---|---|---|---|
| Model capture | How do I record a real model run (predictions + internals) for the workbench? | 🟡 needs a GPU validation run | [model_capture.md](model_capture.md) |
| Model run on raw recordings | How do I run the model on a `.scene` recording without a reference dataset (no ground truth)? | 🟡 built, needs an A6000 run | [model_capture.md](model_capture.md) |
| Capture equivalence check | Does capturing change the model's outputs? | 🟡 | [model_capture.md](model_capture.md#equivalence-check) |
| GT-only capture | Can I look at real scenes, GT boxes and calibration without a checkpoint or GPU? | ⬜ | [gt_only_capture.md](gt_only_capture.md) |
| Synthetic runs | Can I try the tool without any model or data? | ✅ | [synthetic_runs.md](synthetic_runs.md) |

## Safety and delivery

| Feature | Answers the question | Status | Page |
|---|---|---|---|
| Reference integrity guard | Can I be sure the original GT project was not modified? | ✅ | [reference_integrity_guard.md](reference_integrity_guard.md) |
| Patch-based integration | How does workspace work get into the GT project, reviewably and reversibly? | ✅ guide · 🟡 first change set | [integration_package.md](integration_package.md) |

## Knowledge

| Feature | Answers the question | Status | Page |
|---|---|---|---|
| Model documentation | What does each part of the model do, with which tensors? | ✅ | [knowledge_base.md](knowledge_base.md#model-documentation) |
| Design study | Why is it built this way, what are the options, and what should change for GT and for 1v5r? | 🔵 | [knowledge_base.md](knowledge_base.md#design-study) |
| Sensor and classical-methods study | What do lidar/radar/camera artefacts look like, and which classical ideas help? | 🔵 | [knowledge_base.md](knowledge_base.md#sensors) |
| Findings register | What known issues exist, and how sure are we? | 🟡 9 confirmed, rest reported | [knowledge_base.md](knowledge_base.md#findings) |
| Assistant guide | How do I get grounded improvement suggestions from Copilot or Claude? | ✅ | [assistant_guide.md](assistant_guide.md) |

## Page template
Each page has: **What it answers**, **How to use**, **What it needs** (capture level, model capabilities), **Limits**, **Related** (decisions, findings, design docs). Add a screenshot under `features/img/` when the feature is verified on real data.

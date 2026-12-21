# Model capture 🟡

## What it answers
How do I record a real model run (predictions plus internals: per-layer predictions, sampling points, sensor contributions, attention, memory selection, track IDs) for the workbench, without modifying the model code?

## How to use (model machine: Linux, CUDA, the model's Python environment)
1. **Make the reference importable read-only** (no `pip install -e`):
   ```bash
   export PYTHONPATH=$REF/xtorch_usecases/src:$REF/xtorch/src:$REF/xtorch_common/src:$REF/xtorch_extensions/src:$REF/xcontract/src:$REF/xusecases/src:$REF/loomy/src:$REF/loomy_usecases/src:$REF/evil/src:~/GT_Research_Workspace/adapters/capture
   ```
2. **Capture:**
   ```bash
   python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/trifocal.ckpt --overrides loomy_data_config.use_local_dataset=False --split TEST --level detailed --sequences 2 --max_frames 30
   ```
   `--config_name` selects any registered config. The default is the **online 1v5r trifocal config** (1 camera + 5 radars,
   no lidar; decision 0006). The lidar GT config stays fully supported: `--config_name
   sparse_detection_temporal_ground_truth_loomy` (with the reference's local test data as the offline lidar smoke test:
   `--data_root <copy of dyo_ground_truth_loomy in the workspace>`).
3. **Copy** `artifacts/runs/<run_id>/` to the workstation; it appears in the run selector.

| Capture level | Content | Size per frame |
|---|---|---|
| `minimal` | Detections and GT | small |
| `standard` | Plus all slots per layer, track IDs, memory selection | small |
| `detailed` | Plus sampling points, camera projections, sensor norms, attention top-K | ~0.9 MB |
| `full` | Plus embeddings and feature-map norms | ~6 MB |

### Speed: timing, workers, parallel captures (W33)
- Every capture logs per-frame timing (data wait, to GPU, forward, capture + write) every few frames, a summary with
  a hint at the end, and writes `_env/timing.json` into the bundle (`gtdebug_capture/timing.py`).
- `--num_workers N`: DataLoader workers. Frames are put back in sequence order before the datamodule hook and the
  model (`ordering.py`): one sequence at a time, frames of later sequences wait in RAM (bounded), and frames of one
  sequence arriving out of order stop the capture with a message instead of producing wrong temporal results. Use
  with `--max_frames`.
- `--shard i/N` keeps only recordings of shard i (stable CRC32 of the recording name).
  `python -B -m gtdebug_capture.run_parallel --parallel N -- <options>` starts N captures with shards 0..N-1 (one
  bundle each, `<run id>_p<i>`, a total `--sequences K` split over them, output prefixed `[p<i>]`, Ctrl-C reaches all).

### Radar scans per sensor: `--radar-frames-per-sensor K` (decision 0008) 🟡 not yet run on a real model
- `K` (1..12, default: the model's own 6 = training) is how many of the newest radar scans per sensor the model's voxelizer keeps. It is set in process on the built model (instance attribute `_accumulation_num_frames` of every `RadarPypillarsVoxelizer`); the reference is not changed. `EVAL_RADAR_FRAMES` in `25_eval_capture.sh`, field "Radar scans per sensor" in Run Control (Evaluate a checkpoint). The data loader's 0.6 s window holds about 12 scans per sensor, so 12 is the most that can reach the voxelizer; more would need a loader change.
- K>6 is outside training; K<6 is a sensitivity probe; a K above the scans left after the latency cut changes nothing. The run is a what-if, not a reproduction.
- Fails loudly: no voxelizer found, attribute missing or not an int, instances that disagree, pre-voxelized radar input, `--no-model`, or a first frame with radar data in which the voxelizer never ran.
- Every capture records `manifest.source.radar_accumulation` (`voxelizer_frames_per_sensor`, `requested`, `model_default`, `overridden`, `instances`, `latency_s`, `window_s`, `status`); the Sensor Player analysis reads it. Parallel parts must agree; a head-only re-run (`27_head_replay.sh`) cannot change it; the What-if server re-runs the encoders with k=6 and warns for a run with another k.

### Radar point filter (experimental): `--radar-point-filter RULES` (decision 0012) 🟡 fake-tested only
- Drops radar points before the model sees them, to test "is it this clutter?" (e.g. static points below the road, weak static points behind the curb). `EVAL_RADAR_FILTER` in `25_eval_capture.sh`, field "Radar point filter (experimental)" in Run Control (Evaluate a checkpoint); empty = off.
- Rules: `FIELD OP NUMBER` joined by `&` (all must hold), rules joined by `;` (a point is dropped when any rule matches). OP `< <= > >= == !=`, `abs(FIELD)` allowed. Fields: the model's point columns `x y z radial_velocity_over_ground rcs delta_t device_role device_model` and derived `range_m azimuth_deg abs_vr_og is_static scan_age` (same meaning as in the Sensor Player). Presets: `static_below_ground` (`is_static == 1 & z < -0.3`), `static_weak` (`is_static == 1 & rcs < -15`), `static_side` (`is_static == 1 & abs(azimuth_deg) > 45`), `old_scans` (`scan_age >= 3`). A NaN never matches. Example: `static_below_ground ; rcs < -20 & scan_age >= 2`.
- How it acts: the voxelizer's own mask runs first (NaN, latency, k newest scans, |v_r_og|, window, its asserts), then the rules are ANDed in (instance-level wrapper of `_create_valid_points_mask`, the reference is not changed). The grid crop and voxel caps come after, unchanged.
- Recorded in `manifest.source.radar_point_filter` (`spec`, `rules`, `points_model_kept`, `points_dropped`, `dropped_share`, `dropped_per_rule`) and a bundle note; parallel parts are summed (different rules refuse the merge). The Sensor Player's `model_used` applies the recorded rules, so "hide points the model does not use" hides the dropped points too.
- Fails loudly: no radar voxelizer, `--no-model`, a rule on a column the point tensor lacks, or radar data that never reached the wrapped mask. A head-only re-run cannot change it (the encoders do not run).
- Extending: a derived field is one entry in `backend/gtdebug_backend/radar_scans/point_filter.py` `DERIVED`; a new model radar feature column is picked up by the capture from `RadarPointFeatureIndex` automatically (add its name to `EXTRA_FIELDS` so the GUI check accepts it).
- Workflow: run the same sequences twice (no filter / with the filter), open both in Compare; check that the FPs go and the TPs stay.

### Only some Loomy splits
`--split_sha a1b2c3d[,0f1e2d3]` keeps only recordings whose `split_hash` matches (full SHA or a unique prefix of at
least 7 characters). The filter wraps each task iterator's own recording filter (`gtdebug_capture/split_filter.py`),
logs the recording counts before and after, and records the SHAs in the manifest (`source.split_shas`).

### Raw recordings without Loomy: `--source scene` (decision 0005, W37-0) 🟡 not yet run on a real recording
Recompute the model on raw Cassandra `.scene` recordings with no Loomy dataset, through the reference's own sequence
reader (`CassandraSceneDataModule`, as the sequence runner). It is a debugging source; Loomy stays the evaluation
reference.
```bash
sh commands/18_scene_probe.sh   # EVAL_SCENE=/abs/path/fake_scene_001.scene: what the reader finds (no checkpoint, no GPU)
EVAL_DATA=scene EVAL_SCENE=/abs/path/fake_scene_001.scene EVAL_FRAMES=40 sh commands/25_eval_capture.sh
# or: python -m gtdebug_capture.run_capture --source scene --scene /abs/path/list.yaml --config_name <cfg> --checkpoint <ck> ...
```
- **Input:** one `.scene` file, or a YAML list (scene id -> `start_frame_id`, `num_frames`, `every_n_frames`; ids are
  resolved in `--scene_root`, default the YAML's parent's parent: our own default for the layout `<root>/<id>/<id>.scene`; the reference derives its base from the configured scene file, so pass `--scene_root` to be explicit). Absolute paths only. Scenes inside the reference are refused
  (`--allow_data_read_from_reference` overrides). `--sequences` picks scenes (a number = the first N, or ids);
  `--max_frames` / `--max_total_frames` / `--max-wall-s` limit the run.
- **Reader options** (flags of `scene_source.py`, `EVAL_*` variables of the command, fields of Run Control):
  `--scene_start`, `--scene_every_n`, `--syscal`, `--odometry_source` (auto | autobox | imu_gt_trajectory | flexray | getk),
  `--radar_source` (hdf5 | getk), `--mock_calstorage`, `--camera_timesync`, `--camera_context` (A | B | none).
  CAS recordings need `getk` radar and odometry plus the mock CalStorage and a syscal JSON; hdf5 radar data exists in
  recordings from 2024-12-03.
- **Temporal state:** one data module per scene; the first frame of each scene resets the model's memory (the reader's
  first-frame flag). Batch size 1 and one data worker are fixed (the reference's predict loader uses spawn).
- **No ground truth.** The manifest has `source.data.gt = false`. The workbench shows detections, sensors, sparse
  internals and the Sensor Player. The summary (`/api/summary`) says `has_gt: false`: per-class and total TP / FP / FN,
  precision / recall, calibration precision, FP hypotheses and the worst frames are `null` / empty, and only the
  detection counts (`totals.detections`, `per_class[].detections`) and the score histogram remain; the Overview draws
  just those (no TP / FP / FN tiles, no calibration, hypothesis or worst-frames cards, no B-vs-A good / bad deltas).
  Studies that need GT (`requires gt`, including compare studies when run B is a recording) are skipped, and the
  Diagnostics real-data GT check reports a GT-less run instead of a warning. Matching, FP / FN investigation, the
  explain matching / DN replays and the FP Backtrace outcome are unavailable (links "missing"). The default level is
  `detailed`; `explain` is refused (the command lowers it to `detailed`). Ground-truth configs
  (`*ground_truth*`, GT boxes as model input) are refused too.
- **Refused with a recording:** `--split_sha`, `--shard`, `--data_root`, `--dataset_name`, batch > 1, more than one
  worker, side-by-side captures (`run_parallel --parallel` above 1), the what-if model server (`26_live_server.sh`),
  ground-truth configs. Head-only re-runs: a run saved with head inputs records `data_source: scene` in its meta, and
  `head_replay` then passes `--source scene` so the Loomy data path is skipped; no scene is read again (the saved head
  inputs hold everything). Unit-tested with fakes only.
- **Raw radar fields (MI-T-01):** `--radar-debug-fields auto|a,b` (with `--sensor-points`) stores the raw fields the
  model does not use (SNR, quality flags, raw `radial_velocity`, ambiguity interval, sensor id ...) as tensor
  `s0.radar.debug` [K, D], one row per kept radar point, beside `s0.radar.points`. The model input is bit-identical with
  and without the option (test `tests/capture/test_scene_source.py::BitIdentityTests`). The raw fields are cast to
  float32 (int64 / uint64 values lose precision above 2^24), the column names are fixed by the first frame (a frame with
  another field set is stored without them and counted in `debug_frames_dropped` of the sensor spec), and `--no-model`
  does not support the option yet. The raw-recording run script (`25_eval_capture.sh`, `EVAL_DATA=scene`) now defaults to
  `EVAL_RADAR_DEBUG=auto` (`0` turns it off) and prints the disk estimate (about 1.8 MB per frame). In the AEB overnight
  path (`EVAL_AEB_CLIPS=1`) the default is OFF (the recorder ring would hold the point clouds as lists, about 14-34 MB per
  frame); an explicit `EVAL_RADAR_DEBUG=1` warns, and then the debug tensor is kept only inside the recorder windows. With `common_transforms`
  the debug fields are switched off and the manifest notes say so. Reader: the Sensor Player and the Radar attributes tab
  ([radar_attributes.md](radar_attributes.md)).
- **Cost:** the reference's predict loader uses a spawn worker, and every scene gets its own data module, so each scene
  pays a worker start-up (imports of the reference stack) before its first frame.
- **Reproducibility:** `manifest.source.data` records the options, the odometry / radar source, a checksum of the syscal
  file and, per scene, the file, `index_sha256`, window and `every_n_frames` (`schemas/README.md`).
- **A6000 checklist (open):** 1. `18_scene_probe.sh` on one recording: `data_formats` importable, the raw radar keys
  listed. 2. A short run (`EVAL_FRAMES=5`). 3. Parity: one recording that is also in a Loomy dataset, run both ways,
  compare in the Compare tab (preprocessing differences are likely: odometry source, camera size, point filtering).
  4. CAS: getk + mock CalStorage + syscal, camera context `A`, camera timesync CL061. 5. Check `source.data.origin`: for the current
  trifocal configs it is `config` (their `seq_runner_data_config` comes from `get_run_config_loomy_trifocal`, which
  already sets the TV output size and trifocal cameras); `trifocal_builder` / `mono_default` are fallbacks for configs
  without that field and have not been seen on a real config. 6. `TEMPORAL_STATE` and `RECORDING_META` inputs are listed by the
  config but not produced by the reader; lidar and GT-dependent configs on recordings are unverified.

### Local mirror of a remote split (W33 step 4) - NOT YET RUN AGAINST AZURE
Download the recordings of some split SHAs (or a whole split) once to a local disk, then run every capture and
validation step on that copy instead of reading Azure again. `gtdebug_capture/mirror.py`, model environment:
```bash
python -B -m gtdebug_capture.mirror --config_name <cfg> --split TEST --split_sha a1b2c3d          # dry run (default)
python -B -m gtdebug_capture.mirror --config_name <cfg> --split TEST --split_sha a1b2c3d --run    # download
python -B -m gtdebug_capture.run_capture ... --data_root <mirror> --dataset_name <name> --split_sha a1b2c3d
```
- **Which dataset:** the config is built with the capture's own `run_capture.build_config`
  (`use_local_dataset=False`); the mirror reads the remote fields `dataset_basepath`, `dataset_name` and
  `dataset_version[<split>]` of `loomy_data_config` and forms the index `<basepath>/<usage>/dataset_index` and the
  dataset `<name>_<usage>` with the reference's `get_dataset_index_location` / `get_dataset_name`
  (`xtorch_common/datasets/loomy/dataset.py:22-35`). A `None` version means the latest in the index.
- **Which recordings:** the remote recordings table (`get_all_recordings_metadata`: `split_hash`, `partition_id`)
  gives the partitions of the requested SHAs (prefixes resolved to full split hashes). Without `--split_sha` the whole
  split is mirrored, which needs `--all` (it can be terabytes).
- **How it downloads:** `loomy.tools.download_dataset.download_dataset`, the body of the reference's ADA downloader
  (`loomy_usecases/ada/pipelines/download_ada_dataset.py`). It copies the catalog and the raw data (images, point
  clouds, labels) into `<mirror>/data_lake` and rewrites the storage locations, filtered by `split_hash`, restricted
  to one source partition when all recordings sit in one. The filter uses the dataset's own recording type from the
  index (the ADA tool hard-codes `AdaRecording`, and Loomy silently ignores a filter for a type the index does not
  hold, which would download the whole split). Loomy's offline converter (`loomy/tools/convert_to_offline_dataset.py`)
  is not used: per partition it only converts the catalog and expects the raw data in the local data lake already,
  and it cannot select split SHAs.
- **Where:** `<root>/<name>_<usage>/v<version>/<all | sha-<hash of the SHAs>>/` (root: `--root`,
  `$GTDEBUG_MIRROR_ROOT`, default `artifacts/data_mirror/`, git-ignored). `--out` picks a folder. Never inside the
  reference. The catalog holds absolute paths into the data lake: do not move a mirror, make a new one.
- **Manifest** `mirror_manifest.json`: request (config, split, SHAs, overrides), remote index / dataset / version,
  recording type, partitions and recordings, the download call, the local index / version / recordings, the capture
  options, the self-check, state (`running` / `complete` / `failed`), times, host. A second call with the same
  request finds a complete manifest and downloads nothing; a lock file stops two runs writing one mirror.
- **After the download** the mirror checks that every requested split hash is in the local index (warns about
  extra ones) and builds the capture config again with the mirror's capture options to confirm that
  `get_effective_dataset_basepath / name / version` now point at the mirror.
- **Capture options:** `--data_root <mirror> --dataset_name <name>`, plus
  `--overrides loomy_data_config.local_dataset_version.<SPLIT>=<N>` only when the config's own local version would
  not pick the mirror's version (a config without `local_dataset_version` falls back to the REMOTE version numbers).
  `--capture-args <mirror>` prints them; `--capture-args-for --config_name X --split S [--split_sha ...]` finds the
  newest complete mirror covering those SHAs; `--find` lists mirrors. These three are stdlib only.
- Commands: `commands/16_mirror_split.sh` (dry run; `MIRROR_RUN=1` downloads) and `EVAL_DATA=mirror` in
  `commands/25_eval_capture.sh`.

**Unverified until it runs on the A6000 with Azure access** (written from reading the reference; the tests use
fakes): the Loomy calls themselves (`get_dataset_metadata`, `get_all_recordings_metadata` on the remote index,
`download_dataset` with a non-Ray `PipelineConfig`, the local index version, the `StorageConfig` input data lake
value, which the downloader should not read), that the local layout is what the data module reads, that the
`local_dataset_version.<SPLIT>` dotlist override with an enum key merges into the config, download time and disk
size (the index has no byte sizes), and the backlog acceptance: a second capture without network reads and bundles
identical to the remote run.

## 1v5r radar proposals (W38 B7) and the reference evaluator (W38 phase C)
- **Radar proposals** (automatic at level standard and above when the head uses radar queries): a read-only hook on
  the head's radar head records, per radar query slot, the proposal score and centre **before** the reference parks weak
  proposals at the ego origin (below 0.01; finding F-112 / 1V-C1), and whether the slot was parked: tensors `r.prop.*`
  (`schemas/README.md` "Schema 1.5"; `gtdebug_capture/radar_proposals.py`). `r.prop.ref_err` checks that the capture
  repeats the model's own selection (0 m expected). The Queries tab shows a "Radar proposal" card for a radar slot and
  the study `qs.radar_proposals` reports the parked share, parked slots that still give a detection and the proposal
  score of TP vs FP radar detections. Built and tested with fakes; the hook has not run on the A6000 (check
  `r.prop.ref_err` is 0 and that the 32 slots match `q.ref_point`).
- **Reference evaluator** (`--reference-metrics`, `EVAL_REFERENCE_METRICS=1` in `25_eval_capture.sh`, the advanced
  toggle in Run Control; off by default): the task's own `DetectionMetric` (nuScenes protocol: mAP, NDS and the error
  terms, one metric for the full circle and one per FOV sector) is fed the same model outputs and batches as the
  reference's inference module does, and its numbers are written to `manifest.reference_metrics`. The Overview shows
  them as "Reference evaluator" next to the workbench's own precision / recall (two implementations: compare in trend).
  Needs ground truth (not for `--source scene`), one capture at a time (a parallel merge drops it), and the evaluator's
  parquet / plot output is switched off. Built with fakes; the real `DetectionMetric` has not run in the capture.

## Explain capture (schema 1.3)
`--level explain` (= `detailed` + all flags) or individual flags add the internals needed to trace an FP backwards:
- `--explain-logits`: raw logits, top-k funnel (rank, kept, output index), memory selection (boost, kept-by-boost), track decisions.
- `--explain-matching`: Hungarian assignment per layer with the model's own loss matcher, each cost term separately (needs loss GT in the model inputs).
- `--explain-contrib`: exact per-feature-map shares of every cross-attention update, sampling OOB, feature stats.
- `--explain-dn`: a separate no-grad DN replay of the fusion head (configs with DN enabled).
- `--explain-attrib` (`--explain-top K`, `--explain-chunk C`): head-only replays for the FPs/TPs of each frame: per-map / per-sensor / self-attention / memory ablations, gradient × input, attention rollout. Slow: limit with `--max_frames`.

Weights are never changed (fingerprint per frame, sha256 at start and end). Check a bundle with `python -B -m gtdebug_capture.explain.report <run_dir>`; GPU-machine steps: `adapters/capture/EXPLAIN_VALIDATION.md`. Contract: `docs/architecture/EXPLAIN_DESIGN.md` §2, `schemas/README.md` "Schema 1.3".

## Flight recorder (schema 1.4)
For long runs and GT-less online runs (1v5r at 15 Hz): `--recorder` keeps the last `--recorder-pre` frames in memory
(capped by `--recorder-max-mb`), evaluates triggers every frame and writes `pre` frames before and
`--recorder-post` frames after each event at the chosen level; other frames are written at `standard` level or dropped
(`--recorder-background standard|none`). Triggers: `unsupported_birth`, `score_spike`, `sensor_disagreement`,
`kept_by_boost_fp`, `ego_yaw_spike`, `track_flicker`, `fp_burst`, `custom` (`--trigger id:k=v,...`, repeatable, or
`--trigger-config file.toml`; default: all built-in ones). Events go to `events.jsonl`, windows to
`manifest.source.recorder`. The run can be followed while it is written (`progress.json`, `frames.jsonl`; also without
the recorder via `--live-progress`).
```bash
python -B -m gtdebug_capture.run_capture --checkpoint … --level explain --recorder --recorder-pre 30     --recorder-post 15 --trigger kept_by_boost_fp --trigger ego_yaw_spike:deg_s=12 --trigger fp_burst:thr=4
```
A `custom:path=pkg.module:function` trigger runs your Python inside the capture process: only use your own code.

## Feature patches (schema 1.4)
`--patches` (level `detailed`/`full`/`explain`) stores what each selected slot saw at every layer: camera crops from
the input images (converted from the loader's YUV / RGB format), the feature-map neighbourhood of every map, the lidar
BEV occupancy and the radar points around the sampling point. Caps: `--patch-max-slots` (16), `--patch-cam-px` (96),
`--patch-R` (48), `--patch-r` (9), `--patch-bev-m` (8 m), `--patch-radar-k` (32); about 1.9 MB/frame for 4 cameras.

## Camera images and calibration
Every camera input of the batch (`MultiViewFrameData`: images, loader-adjusted intrinsics, extrinsics, camera model)
is written as its own camera view: `images/<seq>/<index>/<camera>.jpeg` (or `.png`) and a frame camera with
`model`, `intrinsics` (+ `cut_angle` for the deformed-cylinder TV cameras), `R`, `t`, `image_size`, `input_id`,
`view`, `native_size`, `image_scale`. Ids: `tv_front|tv_left|tv_right|tv_rear` (CAMERA_TV, 4 views), `fc1`
(CAMERA_FC1), `fc1_trifocal_cnn_far|_mid|_wide` (the trifocal crops, each with its own calibration). The Sensor Player
draws them with GT boxes and points; nothing changes in the backend or frontend.
- Flags (model capture and `--no-model`): `--images` / `--no-images` (default on for `--no-model`, on for model
  captures at `--level standard` and above), `--image-max-px N` (long side, default 1920, `0` = native; the
  intrinsics are scaled with the loader's convention so projections match the stored image), `--image-format
  auto|jpeg|png` (auto = `torchvision.io.encode_jpeg`, else PIL, else stdlib PNG), `--image-jpeg-quality` (90).
- Model captures keep `model.cameras` (the C axis of the camera tensors) unchanged; a model camera gets the image of
  the batch view with the same input id and index (`image_view`), and the batch view is listed separately when its
  calibration differs from the model's (e.g. the GT head maps the deformed TV cylinder to a plain cylinder).
- Projection check per frame (`capture_checks.cameras`) and per run (`manifest.model.camera_export.projection_check`,
  notes): fraction of GT boxes in a camera's field that land in the image; < 50 % flags the camera as `suspect`.
- Size (JPEG q90, estimate): trifocal 1v5r (fc1 1920×1067 + far/wide 1152×640 + mid 1408×512) ≈ 0.8–1.5 MB/frame;
  GT config (4 TV 1536² + fc1) ≈ 2.5–4 MB/frame; PNG ≈ 5–8× more. The exact mean / max go to
  `manifest.model.camera_export.bytes_per_frame_mean|max`.

## All frames per sequence (`EVAL_FRAMES=-1`) 🟡 fake-tested only
`EVAL_FRAMES=-1` (Run Control "Frames per sequence": -1 = all frames; `--max_frames -1` on the command line; `0` stays 0 frames, other negatives are refused with exit 2) means no limit per
sequence: the script does not pass `--max_frames`, the capture reads every selected recording to its end. The progress lines say
"all their frames" and have no planned total (the plan line cannot know the recording lengths), shortfalls are not computed (nothing
is short of "all"), the disk estimate prints "1.8 MB x the number of frames". **Stop rule** (a selective run must not read the
rest of the split): without a limit a selected recording is over once the loader has left it. With batch 1 that is the first
frame of another recording after all selected ones were reached (`--sequences N`: the (N+1)th recording; names: any other
recording after all names were seen); with batches (`--parallel` / `--batch`) a recording is done when it was read and no batch slot
holds it any more, and the run ends when every selected recording is done (`recording_done`, `slots_finished`). One frame of the
next recording is read and discarded. `[summary]` then says `stop reason: all frames of the selected sequences`. The idle stop
(`--idle-stop-batches`) stays as the safety net. **The early stop needs exactly one active Loomy iterator config** (after
`sanitize_iterators`): several (e.g. an occupancy task next to the detection task, `release_temporal_1v5r`) go through
`RoundRobinBalancingIterator` (`iterator.py:436-490`), which interleaves their pieces, so a recording can come back after another one
started; then the data is read to its end, the idle stop ends the run (stop reason `idle stop`) and one line says so. The same
holds when the config itself shuffles at FRAME level. Not with `EVAL_WORKERS>0` (the re-ordering buffer needs a limit: the script
refuses). `26_live_server.sh` and the live server's Run Control form do not accept -1 (the server caches that many frames).
A `--max_frames` of your own in the arguments of `25_eval_capture.sh` still wins over `EVAL_FRAMES`. `29_target_eval.sh` and
`28_capture_bench.sh` keep their own frame counts. Time and size grow with the recording length: try a number first.

## AEB report after a normal eval (`EVAL_AEB_REPORT`, default on) 🟡 fake-tested only
After a successful `sh commands/25_eval_capture.sh` (and `29_target_eval.sh`) the surrogate AEB report of the new run is produced
and its path printed: `tools/aeb/aeb_after_capture.py` does what `sh commands/57_aeb_report.sh <run id>` does with its defaults
(`AEB_PROFILE`, `AEB_EXPECT`, `AEB_GT`, `AEB_SIDECAR` are honoured), in the workspace Python (no torch, no GPU, no server).
- Output: `artifacts/aeb/<run>/<profile>_<key8>/report.md|json|html`, `events.csv`, `sequences.csv`. Never inside the run bundle
  (the report writer refuses that; a test checks that the bundle is byte-identical). The step prints the verdict counts, the report
  path, **its cost in seconds** and how to open it: workbench AEB tab, the run (the tab does NOT read the files above: it computes the
  same deterministic report from the run on demand, in the background; the files are the command-line copy).
- It never fails the eval: any error prints `AEB report: failed (...); the eval is unaffected` and the script exits with the
  capture's code (also a capture that failed skips the step). Skipped, with one line saying why, for a run without detections
  (a `--no-model` export) and for a run without ego motion.
- `EVAL_AEB_REPORT=0` switches it off (Run Control "AEB report after the capture"). It is not the review-clip recorder: `EVAL_AEB_CLIPS=1`
  stays separate and opt-in (a recorder trigger during the capture that keeps low-resolution camera images around activations;
  `commands/58_aeb_overnight.sh`). The report needs the detections and ego motion that every model capture has.
- Cost: grows with the number of frames (about 11 s per 60 frames, measured on the synthetic scenarios); every run prints it.
  The report is stopped after `EVAL_AEB_TIMEOUT_S` seconds (default 300): the line says so and the eval is unaffected (run
  `sh commands/57_aeb_report.sh <run id>` alone for a long run).
- Output also goes into the run's `log.txt` (Run Control shows it). Run Control's row says "ok" as soon as the capture's exit code
  is written, i.e. before the report line appears (it follows within seconds in the log); the row is not held "running" for
  the report on purpose, because that would block the next GPU command while it computes.

## Random recordings (`EVAL_SHUFFLE=recording`, `SENSOR_SHUFFLE=recording`, `EVAL_SEED` / `SENSOR_SEED`) 🟡 fake-tested only
Owner 2026-12-20: shuffle / seed of Loomy for the Sensor Player and Detections. Off by default (`none` = the config's own level,
nothing recorded, bytes unchanged). `--loomy-shuffle recording` / `--loomy-seed N` set `loomy_data_config.shuffle_level` and `.seed`
after the config is built (`loomy_sampling.py`; the reference's `ShuffleLevel`, `xtorch_extensions/datasets/loomy/utilities.py:47-53`).
- Only `none` and `recording` are offered. `recording` shuffles the partition order and the recording order within partitions
  (`iterator.py:333-363`); every recording is still read in order, so `EVAL_SEQUENCES=5` / `SENSOR_SEQUENCES=5` = 5 random
  recordings of the seed (temporal state and parts work as usual). `partition` behaves like `none` at evaluation (the iterator keeps the
  sorted order for it) and `frame` at evaluation is recording order plus out-of-order pieces, which the model memory and the relative
  odometry (`data_module.py:84-86`) cannot use; both are not offered.
- Seed: `EVAL_SEED` / `SENSOR_SEED` (0 .. 4294967295, checked numerically). The same seed gives the same selection (evaluation reseeds
  on every pass: `SeedingMode.RESET_ON_ITER`, `data_module.py:266-268`). With a shuffle and no seed the scripts (25, 51, 52) draw one
  from the clock, print it and pass it, so every shard of a parallel capture has the same seed. The config's own seed is a random
  number per process (`config/data_module.py:66`). Nothing forces `None` for validation or test: the override is honoured (the eval
  configs just default to `None`, `release_temporal/model.py:1040`). Not for `EVAL_DATA=scene`.
- With `EVAL_PARALLEL` / `SENSOR_PARALLEL` the N recordings are split across the shards (each shard reads its share of the shuffled
  order); the shard is recorded next to the seed.
- Record: `manifest.source.sampling = {shuffle, seed (effective), shuffle_requested, seed_requested, config_shuffle, shard}` and a
  bundle note; only when an option was given. Run Control: *Evaluate a checkpoint* (recompute) shows "Shuffle recordings (variety)" and "Seed" in the main form (default none: the same recordings every time); the sensor-export forms keep "Loomy shuffle" / "Loomy seed" under advanced.
- **`.scene` YAML lists** (`EVAL_DATA=scene`): `EVAL_SHUFFLE=recording` passes `--scene-shuffle-seed <EVAL_SEED>`: the scenes of the list are shuffled with the seed before `EVAL_SEQUENCES=N` takes the first N (each scene read in order; `random.Random(seed)`, the same seed gives the same scenes). The seed is in `manifest.source.data.scene_shuffle_seed`. One `.scene` file has nothing to shuffle.
- Unverified until the target: that the shuffled order really gives N random recordings with this reference version, and the
  interplay with `--split_sha` and with parallel shards.

## Reference lidar is opt-in 🟡 fake-tested only
Owner 2026-12-20: "Ref lidar can make the system too slow, enable only if it is explicitly requested." Loading the reference
lidar (up to 460k points per frame) is the slowest step of a config that has it; it is therefore loaded only when asked for.
- **Sensor-only exports** (`--no-model`, `sensor_export.py`, `51_` / `52_sensors_*_config.sh`): the lidar loader streams
  (`REF_LIDAR`, `FRONT_LIDAR`, any `batch_key` with "lidar") are removed from `loomy_data_config.input_stream_configs` after the
  config is built (`ref_lidar.py`). `--with-lidar` / `SENSOR_LIDAR=1` / Run Control "Load reference lidar" keeps them. The
  bundle notes say "reference lidar not loaded (opt-in ...)" (only when something was dropped or kept on purpose: a config
  without lidar, e.g. 1v5r, gets no note and its bundles are byte-identical). **Changes existing sensor exports of a
  `*ground_truth*` config** (it sets no `required_input_data_ids`): they now skip the lidar by default, so they have no lidar
  sensor, and the frame set may differ (frames without a lidar sample are no longer excluded, the sync policy no longer lists the
  lidar streams: `multimodal_dataset.py:1069-1083`, `1233-1281`, `1292`); compare the frame counts with a `--with-lidar` run.
  The loader is kept, with a note, when a task lists it in an explicit `required_input_data_ids` (the lidar-only FRONT_LIDAR
  config, `sparse_detection_temporal/model.py:447`: removing it would change that task's frames) and when no real sync-target
  candidate would remain: a radar or an FC1 image loader (`LIDAR_ONLY_INPUT_MODALITIES`, `ground_truth/definitions.py:73-76`: the
  target would fall back to the label stream or assert, `multimodal_dataset.py:1361-1373`). Other cameras, e.g. TV, are not
  candidates (`:1325-1330`), so camera + lidar without radar keeps the lidar.
  **Sync target changes**: for a GT config the target without `--with-lidar` is the radar instead of the lidar (the policy tries the
  FC1 camera streams first, then lidar, then radar streams: `:1325-1360`). Frames are then timed at radar timestamps and the box
  timing can shift; do not compare `stream_dt_ms` of such an export with one made before without checking (BACKLOG W45). `CAPTURE_CODE_VERSION` is 0.7.0, so exports made with lidar are not
  reused under the new default (the reuse key includes the code version).
- **Model captures**: never touched. A model that uses lidar (`*ground_truth*`, 5v5r1l) keeps it in its input. Its point clouds
  are stored only with `--sensor-points` / `EVAL_POINTS=1` (capped by `--max_lidar_points`); explain / patch lidar windows only
  exist when `--patches` / explain are on and the model has the lidar input. Nothing else stores lidar by default.
- **`--surround-cameras`** adds only the TV camera loader; it never adds lidar.
- **Stdlib reader** (`50_sensors_local_stdlib.sh`, `STDLIB_LIDAR=1` / `--with-lidar`): a frame still needs a lidar sample (the GT
  loader selects frames with it, `dataset.py`), so the frame set is unchanged; only the point decoding and writing is skipped
  (no lidar sensor, no `s0.lidar.points`, no lidar datum to prefetch). `run_checks.py` reports the lidar-in-box numbers as n/a
  (`boxes_with_lidar` null, not 0). `--max-lidar-points` without `--with-lidar` prints a warning (it has no effect).
- Sensor Player: lidar is drawn only if the bundle has a lidar sensor, so an export without it shows none; no frontend change.

## Surround cameras (360 degrees, 1v5r) 🟡 fake-tested only
`--surround-cameras` (script `EVAL_SURROUND=1`, sensor exports `SENSOR_SURROUND=1`, Run Control "Surround cameras (360)"),
**off by default**, display only. The 1v5r configs drop the TV streams from the Loomy loader (`sparse_detection_temporal_1v5r/
model.py:215-219`, `_remove_topview_input_streams` `:406-413`; `num_cams` / `enabled_input_modalities` `:315-325`), so a
normal capture has only FC1. With the option the capture
1. re-adds the reference's own TV loader config after the config is built (`get_input_loader_configs` of `xtorch_common/
   datasets/loomy/config/input.py:553`: `CAMERA_TV_REDUCED_RES`, 1152 px, for a trifocal config as `release_temporal/
   model.py:561-570` does, else `CAMERA_TV`, 1536 px; 4 views front / left / right / rear). Nothing is hand-written;
2. makes the TV streams **optional** (below);
   The added loader gets a PRIVATE batch key (`gtdebug_surround_tv`, not `InputDataId.CAMERA_TV`): the data module's collate
   runs `ada_data_to_sparse_detection_converter`, which builds camera models, camera GT and the camera visibility mask for every
   id of `CameraOrder.camera_ordered_ids` in the batch (`sparse_detection/data_converter.py:119`; `modules/data.py:57-63`), so
   with the reference key the TV cameras would leak into `batch["sparse_detection"]` (explain matching, loss, snapshots). The
   converter and the model never see the private key; a test checks that a converter-like function gives the same task entry
   with and without it. Its loader tolerates corrupt samples (`ignore_loading_errors_threshold_num` very high instead of 5):
   `multimodal_processor` runs all loaders in one try (`multimodal_dataset.py:180-189`), so a TV loader that raised would also
   skip the label loader and lose the frame's GT. A kept frame without the label entry after labelled frames gives a warning
   and a count in the notes / `[summary]`;
3. takes the TV entries out of the batch right after the loader yields it, **before the host-to-device transfer and the
   forward** (`surround.split_tv`), so the model receives the batch it receives without the option (same keys, shapes,
   values; tested), and the 4 x 1536 x 1536 images stay on the host; they are put back only for the camera export
   (`surround.merge_tv` -> `cameras.py`, which writes `tv_front|tv_left|tv_right|tv_rear` with the deformed-cylinder
   model and `cut_angle`, as for a ground-truth config).
A config that already loads TV (a `*ground_truth*` config) is left alone (a note; its TV is a model input and is never taken
out of the batch). Not for `--source scene` (refused), not
with `--no-images` (refused); `--level minimal` turns the images on. It adds no batch blocker: the seam works per batch, any
`--batch`; `--recorder` keeps the TV images in its windows like the other cameras.

**Does adding TV streams change the frames the loader keeps?** By default it would, so the option prevents it. Findings
(reference code, read not run): the synchronisation policy lists all loadable sensor streams
(`multimodal_dataset.py:1292-1330`) but its target stream and time windows do not depend on the TV streams, and
`allow_incomplete_frames` is True (`loomy/core/basic_elements/synchronization.py:93`), so the sync keeps every frame. The
frame acceptor (`multimodal_dataset.py:1233-1281`) however requires every loader of the task unless the task lists
`required_input_data_ids` (`configs/task.py:35`: None = all inputs required; None for the 1v5r sparse-detection task): with
the TV loader added and nothing else, frames without all four TV images would be **dropped** and the evaluation would be on
a different frame set. So `apply` first writes the existing loader keys into `required_input_data_ids` (only for tasks that
have `task_stream_configs`: the data module raises ValueError for a required list on any other task, `data_module.py:383-393`)
and then adds the TV loader: TV is optional, a frame without TV images is kept, the missing views arrive as the loader's ignore data
(invalid, dummy calibration; `cameras.py` skips them with a note). The bundle notes say so; **check `kept` in `[summary]`
against a run without the option** (the `[summary]` line of a surround run ends with `surround: TV images in X of Y frames
(all 4 views in Z)`). A non-None `required_input_data_ids` also switches on the recording-level filter
(`multimodal_dataset.py:418`), so the Loomy drop counter in `[summary]` may differ with surround on (whole recordings are
dropped early); compare `kept`, not the drop counter. Not verified on real data until the target check (BACKLOG W45).
- Trifocal: the 1v5r trifocal config replaces the loader stream list in its own builder (`sparse_detection_temporal_1v5r/
  model.py:296-305`); the option works on the final list, so it needs no special handling beyond picking the reduced-
  resolution TV loader.
- No TV streams in the data (e.g. a dataset without `image_tv_*`): the run does not crash. Frames come with ignore data,
  no `tv_*` view is written, and after 5 frames without any TV image one `WARNING surround: ... probably has no TV streams`
  is printed and noted; the last note and `[summary]` say `NO TV image in any of N frames`.
- Cost per frame (estimate, to be measured): 4 images 1536 x 1536 (trifocal 1152 x 1152) decoded on the host and encoded as
  JPEG q90 about +1.5-2.5 MB per frame in the bundle (PNG 5-8x), plus host RAM for the TV batch (RGB8 4 x 7 MB = about 28 MB
  per frame, times `--batch`; more when the loader keeps 10/16-bit YUV). With `--recorder` the encoded TV images are part of
  the buffered frame payload and count toward `--recorder-max-mb` (raise it, or the oldest frames are emitted early) and 4 YUV-to-RGB conversions on the CPU. `--image-max-px N` downscales the stored images (the
  intrinsics follow); use a small `EVAL_FRAMES` first.
- Workbench: every view with camera images (Detections, sampling cards, Feature maps, Sensor Player, camera dock, camera
  gadget; `features/camera_dock.md`, Camera layout): layout **normal** (default, unchanged) | **surround** (front above, rear below,
  left and right at the sides, FC1 or the wide trifocal crop in the middle; the other crops below) | **360 strip** (left,
  front, right, rear in one row, FC1 below). The switch shows only for frames with `tv_*` cameras. GT and detections are
  projected by the same code as every camera (`core/geometry.js cameraUV`, deformed cylinder with `cut_angle`, tested against
  the backend). Logic and tests: `frontend/js/tabs/surround_logic.js`, `frontend/js/components/cameraLayout.js`,
  `tests/frontend/test_surround.js`, `test_camera_layout.js`; capture side: `adapters/capture/gtdebug_capture/
  surround.py`, `tests/capture/test_surround.py`.

## Ego motion
Ego pose, velocity and yaw rate come from the batch's `EgoMotionData` (Loomy odometry) for model captures and
`--no-model` exports (`frame.ego_motion`, `frame.rel_ego`); model captures check it against the model's relative
odometry (`capture_checks.ego`).

## Equivalence check
Run this before trusting captures. It compares outputs with hooks off, on, and off again:
```bash
python -B -m gtdebug_capture.equivalence --checkpoint … --data_root … --level detailed
```
Expect bit-identical outputs. It also checks shapes (V2) and projections (V3).

## Safety
- Forward hooks only; no monkeypatching.
- Bytecode and caches are redirected; output inside the reference is refused.
- Checkpoints are loaded strictly.
- The F-33 geometry guard refuses `--environment local` runs whose BEV layout no longer matches the head's detection range.

## Limits
- **Not yet run on a real model** (no torch/GPU on the workstation); expect a debugging pass on the first run.
- Batch size 1; eval mode only (DN is shown through the explain replay, not a training step).
- The explain capture is also not yet run on a real model (`EXPLAIN_VALIDATION.md` lists the first-run checks).
- Camera images + calibration (`gtdebug_capture/cameras.py`) are tested with fakes only; GPU-machine checks in
  `EXPLAIN_VALIDATION.md` section C.
- Recorder and patches are not yet run on a real model (`EXPLAIN_VALIDATION.md` sections R and P).
- `--radar-frames-per-sensor` is tested with fake module trees only; check on the model machine that the attribute still exists and that k=6 reproduces the run without the flag.
- See the "Known limitations" list in `adapters/capture/README.md`.

## Related
- `adapters/capture/README.md`
- `docs/architecture/DEBUGGER_DESIGN.md` §4, §9
- `schemas/README.md`

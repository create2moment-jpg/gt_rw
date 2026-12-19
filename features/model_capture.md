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
- `K` (1..12, default: the model's own 6 = training) is how many of the newest radar scans per sensor the model's voxelizer keeps. It is set in process on the built model (instance attribute `_accumulation_num_frames` of every `RadarPypillarsVoxelizer`); the reference is not changed. `EVAL_RADAR_FRAMES` in `25_eval_capture.sh`, advanced field "Radar scans per sensor" in Run Control.
- K>6 is outside training; K<6 is a sensitivity probe; a K above the scans left after the latency cut changes nothing. The run is a what-if, not a reproduction.
- Fails loudly: no voxelizer found, attribute missing or not an int, instances that disagree, pre-voxelized radar input, `--no-model`, or a first frame with radar data in which the voxelizer never ran.
- Every capture records `manifest.source.radar_accumulation` (`voxelizer_frames_per_sensor`, `requested`, `model_default`, `overridden`, `instances`, `latency_s`, `window_s`, `status`); the Sensor Player analysis reads it. Parallel parts must agree; a head-only re-run (`27_head_replay.sh`) cannot change it; the What-if server re-runs the encoders with k=6 and warns for a run with another k.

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

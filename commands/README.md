# commands/: ready-to-run commands

POSIX `sh` scripts with the right options. Machine-specific values go in `commands/env.local.sh`, which is
git-ignored: copy `commands/env.example.sh` and edit it once. Extra arguments are passed through. Run the scripts
with `sh` (or directly), never with `python`.

## Updating the workspace

From the workbench: **Settings > Software Update** (an "Update" badge appears in the top bar of every tab when new
commits wait). It lists the new commits and your local changes, **Update now** runs this script as a Run Control
job (log on the page), then restarts the server in place and reloads the page (tick box, on by default; without it:
**Restart workbench**). Same rules as
Run Control (Linux, workbench on 127.0.0.1). From a terminal:

```sh
sh commands/05_update.sh          # git pull, clean Python caches, uv sync, restart the workbench
```

Local edits (e.g. your configs) are listed and kept; the pull only stops when an update changes a file you edited,
and then `UPDATE_STASH=1 sh commands/05_update.sh` pulls with `--autostash` (your edits are put back after it). It
pulls fast-forward only (a diverged branch is left alone), removes `__pycache__` / `.pytest_cache` / `.ruff_cache`
of the code folders (never `artifacts/`, runs, data, settings or `env.local.sh`), runs `uv sync`, and restarts the
workbench when it runs detached (see "Keep running when SSH drops"; `UPDATE_RESTART=0` skips). Runs started in Run Control keep
running. Run it from a terminal, not from Run Control (it restarts the workbench). Then reload the browser page.

## From the workbench instead of the terminal

Every command here can also be started from the workbench's **Run Control** tab. There you can:
- pick the command and set its options in a form (defaults come from `env.local.sh`);
- press Start, then follow the progress and the live log;
- stop the run;
- open the exported run in the Sensor Player.

Runs started in a terminal show up there too. Starting needs Linux and the workbench on 127.0.0.1, which is the
default (use an SSH tunnel from the laptop). Details are in `features/run_control.md`.

```sh
sh commands/60_workbench.sh        # then open the Run Control tab
```

## Validation: a config OR a preset (24_validate.sh)

One command validates any config; the fixed trifocal / GT set-ups are presets of it. Set **either** `VAL_CONFIG`
(+ `VAL_DATA`, `VAL_SPLIT`) **or** `VAL_PRESET`; with a preset, config / data / split come from the preset and the
others are ignored (the log says which). `VAL_CHECK`: quick (S0-S2) | full | stages (`VAL_STAGES`) | dry_run.

```sh
# default = the 1v5r trifocal config; a lidar GT config is chosen explicitly (here: lidar-only variant)
VAL_CONFIG=sparse_detection_temporal_ground_truth_loomy_lidar_only VAL_CHECK=quick sh commands/24_validate.sh
VAL_PRESET=gt_remote VAL_CHECK=full sh commands/24_validate.sh   # = 31_full_gt_remote.sh
```

Presets: `trifocal_remote`, `trifocal_local`, `gt_local_testdata`, `gt_remote`. The old scripts (`20`, `21`, `22`,
`30`, `31`, `40`, `01`) still work in the terminal; Run Control offers only `Validate a checkpoint`.

## Run folders and logs

Every command creates `$COMMAND_RUNS_ROOT/<YYYY_mm_dd_HHMMSS>_<script>/`. The default root is
`artifacts/command_runs/`; set `COMMAND_RUNS_ROOT` in `env.local.sh` to use your own folder. Each run folder holds:

| File | Content |
|---|---|
| `log.txt` | all output, each line timestamped |
| `command.txt`, `env.txt` | the exact command; date, host, git commit, python, reference, config/split/checkpoint values |
| `exit_code` | set when the command ends |
| `report/` | the validation report (validator commands); with `RUN_PROFILER=1` where the time went (`profile.txt`, or `report.html` of a capture) |
| `bundle` | link to the exported run in `artifacts/runs/` (capture/export commands), plus `bundle_path.txt` |

- `$COMMAND_RUNS_ROOT/latest` points to the newest run: `tail -f artifacts/command_runs/latest/log.txt`.
- A heartbeat line is added every 30 s while a command runs (`HEARTBEAT_S`): elapsed time and frames written so far.
- The capture prints timestamped phases: config built (with **which data path Loomy reads**, LOCAL or REMOTE),
  data setup (opening a remote index can take minutes), the first batch, then one line per frame with frames/s.
- Orientation: each validation step starts with a `▶ step N: <name> - <what it does>` line, which also says whether
  it reads the data again. Every step is its own process, so the same frames are read several times (data check,
  equivalence, captures); there is no shared cache between steps yet (BACKLOG W33 step 4).
- Colours in the terminal: step and stage lines bold cyan, data / filter / plan / timing lines cyan, PASS green, WARN
  yellow, FAIL / errors red, heartbeats dim. `log.txt` stays plain text; `NO_COLOR=1` turns the colours off. Run
  Control colours its log the same way.

## Settings: one file per tool
- `commands/` scripts read only `commands/env.local.sh` and pass `--no-defaults-file` to the validator.
- `config/validation.local.toml` applies only when you call `tools/validate/run_validation.sh` or `validate_gpu.py`
  directly.

## Export reuse: no download when nothing changed
`51` / `52` record what each export contains (`artifacts/runs/<run id>/.export_key`): config, split, data source,
sequences, frames, extra arguments and the capture code version. Asking for the same export again reuses that bundle
(no Loomy / Azure download); a change in any of these, a newer capture version (e.g. the camera export), or
`FORCE_EXPORT=1 sh commands/52_sensors_remote_config.sh` exports again. Failed or still-running exports are never
reused. Exports made before this feature have no key and are exported once more.

## Where the data comes from: the config decides

Loomy reads the paths of the config you name (`--config-name` / `SENSOR_CONFIG`), from that config's
`definitions.py`. No path is hard-coded in the workspace.

| Setting | Loomy reads |
|---|---|
| `use_local_dataset=True` (the capture's default) | the config's `local_dataset_basepath` (`LOCAL_DATA_ROOT` replaces it) |
| `use_local_dataset=False` (the remote commands) | the config's `dataset_basepath` (Azure; needs Azure access on that machine) |

## Without a checkpoint: look at sensor data

| Script | Needs | What it does |
|---|---|---|
| `50_sensors_local_stdlib.sh` | nothing (works on any machine) | Exports the reference's local Loomy test data (5 cameras, lidar, radar, labels, ego motion) with the stdlib reader |
| `51_sensors_local_config.sh` | model env | Sensor-only export through the config's own pipeline, local data (`use_local_dataset=True`) |
| `52_sensors_remote_config.sh` | model env | The same with remote data (`use_local_dataset=False`) |
| `53_data_checks_remote.sh` | model env | Validator S0 + S1 (environment, Loomy data, frame spacing, ego motion, label cap) on remote data |
| `61_workbench_validation.sh [gpuval_<id>]` | nothing | Opens the captures of the newest (or a given) validation run in the workbench, also while it is still running |
| `55_fix_bundle_classes.sh <run id>` | nothing | Repairs GT class ids in an already exported run (the "422 schema_error gt[i].cls" message) |
| `56_bundle_check.sh [<bundle or gpuval_ folder>]` | nothing | Checks every frame of capture bundles with the workbench's schema rules ("SchemaError", validation S2 `open_cap_*`); default: the captures of the newest validation. Result in log.txt; send log.txt, bundle_check.json and *_frame_head.txt from its run folder |
| `57_aeb_report.sh <run> [<run> ...]` | nothing (no torch, no GPU) | Surrogate AEB simulation on the predictions of exported run(s), no GT needed: does an AEB activate, where and why. `AEB_EXPECT=none` for a normal (known-negative) drive; `AEB_PROFILE` default / gated / evaluator_corridor; `AEB_SIDECAR`, `AEB_GT`. Several runs or `AEB_FOLDER=<dir of runs>` = screening: one aggregate (false activations per hour / km with intervals, review queue CSV + session) in `artifacts/aeb/_screen/`, prints `GTDEBUG_AEB_SCREEN {json}`. Writes `artifacts/aeb/<run>/<profile>_<key8>/report.md` etc.; prints `GTDEBUG_AEB_REPORT {json}` (W39, decision 0007; needs `chmod +x` / `git update-index --chmod=+x` once) |
| `58_aeb_overnight.sh <folder of .scene \| list file>` | model env + GPU + checkpoint (`AEB_DRY_RUN=1`: nothing) | Overnight AEB recompute over many recordings (raw recordings at 15 Hz, every frame, are the primary source; Loomy 2 Hz is flagged coarse): per recording `25_eval_capture.sh` with `EVAL_AEB_CLIPS=1` (recorder trigger `aeb_activation`, low-res images), then the surrogate report with clips into the review store. Resumable (done markers in `<out>/overnight/<batch>/state`), a failed recording is recorded and skipped, up-front run-time estimate, batch report `artifacts/aeb/batches/<batch>/batch.html\|csv`. `AEB_BATCH`, `AEB_EXPECT` (none = known-negative drives), `AEB_PROFILE`, `AEB_STAGE`, `AEB_PRE_S` / `AEB_POST_S`, `AEB_FRAMES`, `AEB_TIMEOUT_MIN` (default 3 x the estimate, at least 30 min; the process tree is killed), `AEB_REDO`, `AEB_DRY_RUN`. Review in the workbench: AEB tab, Review (W39, decision 0007 addendum; needs `chmod +x` / `git update-index --chmod=+x` once) |
| `18_scene_probe.sh` | model env (no checkpoint, no GPU) | What the reference's sequence reader finds in a raw `.scene` recording (`EVAL_SCENE=/abs/fake_scene_001.scene`): cameras, radars, lidars, odometry source, frame count, raw radar field names of the first frames. Prints `GTDEBUG_SCENE_PROBE {json}`; `--streams` (`PROBE_STREAMS=1`) also lists every stream and the raw CAN / FlexRay ids, counts, rates and payload samples of `.recbin` files, `--around <s>` (`PROBE_AROUND`) the ids whose payload changes near that time; run it before `25_eval_capture.sh` with `EVAL_DATA=scene` (W37-0, decision 0005; needs `chmod +x` / `git update-index --chmod=+x` once) |
| `28_capture_bench.sh` | model env + GPU + checkpoint (`BENCH_RANDOM_WEIGHTS=1`: none) | Batch-size bench of the capture (W42): the same capture for a matrix of batch sizes x data workers (`BENCH_BATCH=1,2,4,8`, `BENCH_WORKERS=0,6`, `BENCH_FRAMES=40` per sequence, `BENCH_SEQUENCES` (default = the largest batch: one sequence per batch slot), `BENCH_REPEATS=3`, `BENCH_LEVEL`, `BENCH_PROFILE=L0\|off\|off,L0`, `BENCH_TIMEOUT_S`, ...), each run profiled (L0); writes `artifacts/bench/<tag>/bench.md` + `bench.html`: fps, slot fill, ms per frame and per forward, the cost per frame and the time per forward by stage, and a recommendation (cells with fewer sequences than the batch are never recommended; skip time is shown separately). Only `profile/` + `manifest.json` of each run are kept (`BENCH_KEEP_BUNDLES=1`: all). Use local data on a quiet GPU (`features/profiling.md`; needs `chmod +x` / `git update-index --chmod=+x` once) |
| `29_target_eval.sh` | model env + GPU + checkpoint + local data | No arguments needed: target check of the batched eval with the owner's setup (local data, TEST, 10 sequences x 30 frames, level full, batch auto, workers 0, profile L0). Ends by itself with a `[summary]` line (stop reason, shortfall, Loomy-reported dropped frames); profile report in `<run>/profile/report.html`. Any `EVAL_*` variable overrides a default (needs `chmod +x` / `git update-index --chmod=+x` once) |
| `29_target_bench.sh` | model env + GPU + checkpoint + local data | No arguments needed: the recommended batch-size bench (`28_capture_bench.sh` with batch 1,2,4,8 x workers 0,6, 40 frames, 5 repeats, level minimal, local data, L0) -> `artifacts/bench/<tag>/bench.md\|html` with a recommended batch size and worker count. `--dry-run` lists the cells and the worst-case time. Any `BENCH_*` variable overrides a default |
| `60_workbench.sh` | nothing | Starts the workbench. Open the Sensor Player tab and pick the exported run. Prints the SSH command for laptop viewing |

## Local mirror of remote data: download once, evaluate many times (W33 step 4)

`16_mirror_split.sh` (model env, Azure access, no checkpoint) copies the recordings of some split SHAs (or a whole
split) of the config's REMOTE dataset to a local disk: the catalog and the raw data, with the reference's own Loomy
downloader (`gtdebug_capture.mirror`, details in `features/model_capture.md`). The default is a **dry run** that prints
the remote index, dataset and version, the partitions and number of recordings, and the target folder.

| Variable | Default | Meaning |
|---|---|---|
| `MIRROR_CONFIG` | `EVAL_CONFIG`, else the 1v5r trifocal | config whose remote dataset is mirrored |
| `REMOTE_SPLIT` | `TEST` | split |
| `SPLIT_SHA` | (whole split) | split SHAs to mirror; a whole split also needs `MIRROR_ALL=1` |
| `MIRROR_RUN` | 0 | `1` downloads; otherwise dry run |
| `MIRROR_ROOT` | `artifacts/data_mirror` (git-ignored) | where mirrors go (a fast local NVMe disk); 25 looks there too |
| `MIRROR_CONCURRENCY` | Loomy's 4 | parallel downloads inside Loomy |

```sh
SPLIT_SHA=a1b2c3d sh commands/16_mirror_split.sh                     # dry run: what would be downloaded
SPLIT_SHA=a1b2c3d MIRROR_RUN=1 sh commands/16_mirror_split.sh        # download (a second run reuses it)
EVAL_DATA=mirror SPLIT_SHA=a1b2c3d sh commands/25_eval_capture.sh    # evaluate on the local copy
```

The mirror writes `mirror_manifest.json` (what, when, from where, partitions, split SHAs, capture options); the same
request again downloads nothing. `EVAL_DATA=mirror` takes `MIRROR_DIR`, or else the newest complete mirror for the
same config (`EVAL_CONFIG`), split (`EVAL_SPLIT`) and `SPLIT_SHA` under `MIRROR_ROOT`, and adds its `--data_root` /
`--dataset_name` (and, if needed, a local version override) to the capture. Use the same config and split for 16 and
25 (16 uses `REMOTE_SPLIT`, 25 uses `EVAL_SPLIT`).

**Not verified yet:** this has not run against Azure. On the A6000, check the dry run first, then one small SHA with
`MIRROR_RUN=1`, then `EVAL_DATA=mirror` against `EVAL_DATA=remote` on the same SHA and frames (bundles should be
identical, and the second capture should not touch the network). In Run Control, Source = Mirror uses it; the
Source rows show which mirror that is (`17_data_source.sh`, which prints a config's remote / local / mirror data as
one `GTDEBUG_DATA_SOURCE {json}` line: `DS_CONFIG=<config> sh commands/17_data_source.sh`).

## With a checkpoint: evaluate the model and look at it

`25_eval_capture.sh` runs the model with a checkpoint on the data you choose and writes one capture to
`artifacts/runs/<run id>`. The workbench lists it right away: Detections, FP / FN Investigation, FP Backtrace,
Sparse Internals, Queries, Tracking. There are no validation stages; this is the run for looking at what the model
does. Options, in `env.local.sh`, on the command line or in the Run Control form:

| Variable | Default | Meaning |
|---|---|---|
| `EVAL_CONFIG` | 1v5r trifocal | config; `*ground_truth*` configs use `GT_CHECKPOINT_PATH` |
| `EVAL_CHECKPOINT_PATH` | `TRIFOCAL_CHECKPOINT_PATH` / `GT_CHECKPOINT_PATH` | checkpoint |
| `EVAL_DATA` | `remote` | `remote` (the config's `dataset_basepath`), `local` (`local_dataset_basepath`, or `LOCAL_DATA_ROOT`), `mirror` (a copy made by `16_mirror_split.sh`; `MIRROR_DIR` or the newest matching one) or `scene` (raw `.scene` recordings, no Loomy, no ground truth: see below) |
| `EVAL_SPLIT` | `TEST` | split (local test data: `TINY_VAL`) |
| `EVAL_SEQUENCES`, `EVAL_FRAMES` | 1, 20 | sequences (number or names) and frames per sequence |
| `EVAL_AEB_CLIPS` | 0 | `1` adds the recorder trigger `aeb_activation` (windows around AEB activations, `EVAL_AEB_STAGE` fcw, `EVAL_AEB_PRE_S` 4.0, `EVAL_AEB_POST_S` 1.5, `EVAL_AEB_FPS`, `EVAL_AEB_PROFILE`) and low-res images; level becomes `standard` unless `EVAL_LEVEL` is set (W39) |
| `EVAL_LEVEL` | `explain` | `explain` records everything the FP Backtrace needs; `detailed` / `standard` are smaller |
| `SPLIT_SHA` | (whole split) | only these Loomy split SHAs, see below |
| `EVAL_WORKERS` | 0 | DataLoader workers; frames are put back in sequence order for the temporal model (needs `EVAL_FRAMES`) |
| `EVAL_PARALLEL` | auto | batch size: sequences at once (auto = the config's eval `batch_size_val`, never more than the sequences asked for). Levels minimal..full: ONE capture, that many sequences per model forward (one per batch slot). Explain / patches / head inputs: that many captures side by side, merged into one bundle |
| `EVAL_BATCH_MODE` | auto | `model` (model batch only) or `processes` (always captures side by side), for comparing |

Model batch parity: capture the same sequences with `EVAL_PARALLEL=1` and with the batch, then compare them:
`PYTHONPATH=adapters/capture python -B -m gtdebug_capture.compare_bundles artifacts/runs/<A> artifacts/runs/<B>`
(per frame: detections by query slot, score and center differences, SAME / DIFFERENT).

Speed (W33): every capture logs where a frame's time goes (`timing (last 10 frames, per frame): data wait ... · to
GPU ... · forward ... · capture + write ...`) and a summary at the end, also in the bundle (`_env/timing.json`). When
"data wait" dominates (remote data, the usual case), raise `EVAL_WORKERS` (e.g. 8) and/or `EVAL_PARALLEL` (e.g. 4).
The same works for the sensor exports (`SENSOR_WORKERS`) and the validations (`VAL_WORKERS`, which also checks
that 0 and N workers give identical bundles in S2).

360 degree view of a 1v5r run (display only, off by default): `EVAL_SURROUND=1 sh commands/25_eval_capture.sh` (sensor
exports: `SENSOR_SURROUND=1 sh commands/52_sensors_remote_config.sh`, same for `51_`) also saves the 4 surround (TV)
cameras as the views `tv_front|tv_left|tv_right|tv_rear`; the Detections tab then offers the camera layouts "surround" and
"360° strip". The model input is unchanged (the TV entries leave the batch before the forward) and the TV streams are
optional, so the kept frames are those of a run without it; a dataset without TV streams gives a `WARNING surround` after 5
frames and no `tv_*` views. Costs 4 more images per frame: start with a small `EVAL_FRAMES`.

`EVAL_FRAMES=-1` = all frames of each selected sequence (the run ends when the loader has left the last selected one; not with
`EVAL_WORKERS>0`). After a successful `25_eval_capture.sh` / `29_target_eval.sh` the surrogate AEB report of the run is printed
(`EVAL_AEB_REPORT`, default on, 0 = off; `AEB_PROFILE` / `AEB_EXPECT` apply; written to `artifacts/aeb/`, never fails the eval; the
review clips stay `EVAL_AEB_CLIPS=1`). `EVAL_SHUFFLE=recording` / `SENSOR_SHUFFLE=recording|partition|frame` with `EVAL_SEED` /
`SENSOR_SEED` give random recordings (or, for sensor exports, random frames) for the player; frame is refused for a model capture.

Reference lidar is opt-in (slow, up to 460k points per frame): sensor exports (`51_` / `52_`) do not load it unless
`SENSOR_LIDAR=1` (Run Control "Load reference lidar"); `50_sensors_local_stdlib.sh` reads no lidar points unless
`STDLIB_LIDAR=1`; model captures are unchanged (a lidar model keeps its input, `EVAL_POINTS=1` stores the points);
`--surround-cameras` never adds lidar. A task that lists the lidar as required keeps the loader (note in the bundle).
features/model_capture.md "Surround cameras".

```sh
EVAL_SEQUENCES=3 EVAL_FRAMES=40 SPLIT_SHA=a1b2c3d sh commands/25_eval_capture.sh
```

### Raw recordings without Loomy: `EVAL_DATA=scene` (W37-0, decision 0005)
```bash
EVAL_SCENE=/abs/path/fake_scene_001.scene sh commands/18_scene_probe.sh          # look first
EVAL_DATA=scene EVAL_SCENE=/abs/path/fake_scene_001.scene EVAL_FRAMES=40 sh commands/25_eval_capture.sh
```
`EVAL_SCENE` (required, absolute path of one `.scene` or of a YAML scene list), `EVAL_SCENE_ROOT`, `EVAL_SCENE_START`,
`EVAL_SCENE_EVERY_N`, `EVAL_SYSCAL`, `EVAL_ODOM_SOURCE` (auto | autobox | imu_gt_trajectory | flexray | getk),
`EVAL_RADAR_SOURCE` (hdf5 | getk), `EVAL_MOCK_CALSTORAGE=1`, `EVAL_CAMERA_TIMESYNC=1`, `EVAL_CAMERA_CONTEXT` (A | B | none),
`EVAL_RADAR_DEBUG` (MI-T-01: raw radar fields beside the points, default `auto`; `0` turns it off; about 1.8 MB per frame; turns `EVAL_POINTS` on; default off with `EVAL_AEB_CLIPS=1` (the overnight recorder ring would hold the clouds as lists, 14-34 MB per frame; an explicit value warns). `EVAL_SEQUENCES` empty = every
scene of the list. `EVAL_SPLIT`, `SPLIT_SHA` and `LOCAL_DATA_ROOT` are not used. The run has one capture and one data
worker (`EVAL_PARALLEL` and `EVAL_WORKERS` are forced, with a note), and level `explain` runs as `detailed` (there is no
ground truth for matching). The what-if server (`26_live_server.sh`) refuses `EVAL_DATA=scene`.
`features/model_capture.md` has the A6000 checklist.

## Head-only recompute: the What-if model server

`26_live_server.sh` (GPU, checkpoint) starts the What-if model server (W19). It caches the head inputs of the chosen
sequences / frames (the encoders run once per frame), and then the What-if tab with **engine: model server** re-runs
only the fusion head for each intervention (drop / scale a sensor or map, clear memory, move or inject a query,
threshold / top-k / memory size, ego motion / Δt). It takes the same `EVAL_*` and `SPLIT_SHA` settings as
`25_eval_capture.sh`, so its sequence names match an eval run with the same settings: open that run in What-if.
It runs until stopped (Ctrl-C, or ■ in Run Control). `LIVE_PORT` (default 8790, must match `config/live.toml`),
`LIVE_CACHE_DEVICE` (auto / cpu / cuda), `LIVE_PRECISION` (auto / config / bf16 / fp16 / fp32).

```sh
EVAL_SEQUENCES=3 EVAL_FRAMES=40 sh commands/25_eval_capture.sh    # the run to look at
EVAL_SEQUENCES=3 EVAL_FRAMES=40 sh commands/26_live_server.sh     # then What-if, engine: model server
```

## Only some Loomy splits: split SHA

In a Loomy dataset index every recording has a `split_hash`, the split SHA that the Loomy browser and exports show.
`SPLIT_SHA` (comma-separated, full SHA or a unique prefix of at least 7 characters) restricts a run to those
recordings. It works for the sensor exports (51/52), the data checks (53), the evaluation (25) and every validation
(20/21/22/30/31/40), and in the Run Control form as "Split SHA(s)". The capture puts a filter on each of the
config's task iterators: the config's own recording filter (for example the GT config's manual / auto label rules)
runs first, then only the matching split SHAs stay. The log shows the recordings before and after, and the bundle
manifest records the SHAs. A SHA that is not in the chosen split and dataset version gives no frames, with a message
saying so.

## With a checkpoint: validate the model

| Script | Data | What it does |
|---|---|---|
| `22_quick_trifocal_local.sh` | local (config's local path) | S0-S2 in minutes: the checkpoint loads, frames iterate, capture works |
| `20_quick_trifocal_remote.sh` | remote | The same on remote data |
| `21_full_trifocal_remote.sh` | remote | Full validation, 1v5r trifocal, plus the report zip |
| `30_quick_gt_local_testdata.sh` | local test data | S0-S2 with the GT model (run `10_prepare_local_testdata.sh` first) |
| `31_full_gt_remote.sh` | remote | Full validation, GT model, plus the report zip |
| `40_stage_rerun.sh S3` | remote | Re-run single stages after a fix |

To look at a validation run's captures (r0_standard, explain_fp32, ...), use the run's **open a capture** menu in Run
Control. It links the capture into `artifacts/runs` as `<validation id>.<capture>` and opens it in Detections; nothing is
copied. From a terminal, `61_workbench_validation.sh` still starts a second workbench on the validation folder.

Sequences and frames: each data capture of a validation takes `VAL_SEQUENCES` sequences (default 1; a number or
comma-separated names) with `VAL_FRAMES` frames each (default 20; `--quick` lowers it per stage). Set them in
`env.local.sh`, on the command line (`VAL_SEQUENCES=2 VAL_FRAMES=40 sh commands/20_quick_trifocal_remote.sh`), or in
the Run Control form. Time grows with sequences x frames, and the stage time boxes still apply. While a capture runs,
the log shows its plan and progress, for example
`capture_standard | ... frame 12/40: seqA/11 (sequence 1/2, frame 12/20 of it; ... ~70 s left)`.

## Check the dataset (66_dataset_check.sh)

One check of the data itself over a few or all recordings (Run Control: "Check the dataset"): no checkpoint, no GPU, read only, continues after a stop.
Which checks exist, what they mean and where results go: `docs/dataset_checks/README.md`. `DCHECK_NAME`: `lidar_clock` (default) or `basic_counts`.

```sh
DCHECK_DATA=/data/loomy DCHECK_OUT=/data/checks sh commands/66_dataset_check.sh                   # try: 5 recordings and a time estimate
DCHECK_MODE=run DCHECK_DATA=/data/loomy DCHECK_OUT=/data/checks sh commands/66_dataset_check.sh   # all recordings, both kinds of labels
```

## Data quality: what would we lose? (68_data_quality.sh)

Takes a finished run of the check `label_quality` and shows if its faults pile up in a few splits, and what a limit would leave out by group (Run Control: "Data quality: what would we lose?"; the result stands on GT quality > Training data). CPU only, a few minutes, the dataset is only read. What it means and how to write a policy: `features/gt_quality.md`.

```sh
DQ_RESULTS=/data/checks/label_quality sh commands/68_data_quality.sh                          # report only, nothing is left out
DQ_RESULTS=/data/checks/label_quality DQ_POLICY=my_policy.toml sh commands/68_data_quality.sh # with limits; exit 3 = the list was refused, the log says why
```

## Scene facts without a model (64_scene_facts.sh)

Builds only the facts of the sequences of a local Loomy folder into a results store (Run Control: "Build scene facts (no model)"; also the button
"Build scene facts ..." in the Storage card "Results store"). Scene facts depend on the data only: no checkpoint, no GPU, no torch. Which sensors a model has is chosen when asking (`docs/architecture/SENSOR_SETS.md`, coming next); until then "the camera sees it" means the front camera (`NIGHT_CAMERAS`, default `fc1`, read by the night and by this command alike, so both give the same facts and a later night finds them and computes none again).

```sh
FACTS_DATA=/data/loomy FACTS_STORE=/data/store FACTS_SPLIT=TEST sh commands/64_scene_facts.sh        # check: reads, plans, writes nothing
FACTS_MODE=try   FACTS_SEQUENCES=3 ... sh commands/64_scene_facts.sh   # a few sequences into <store>_rehearsal: size, time, unknown values
FACTS_MODE=build ... sh commands/64_scene_facts.sh                     # all (or the first N); again = continue; Ctrl-C is safe
```

Settings (`FACTS_*`; `FACTS_DATA` and `FACTS_STORE` have no default): `FACTS_MODE` (check | try | build, default check), `FACTS_SPLIT` (TEST),
`FACTS_SEQUENCES` (empty = all), `FACTS_WORKERS` (auto), `FACTS_GROUPS` (empty = all; a store without all groups must be completed later),
`FACTS_DATASET_NAME`, `FACTS_DATASET_VERSION` (default 14). The end of the log lists: sequences done, failed with the reason, size, time, the
share of unknown values per group, and what comes next. When the run is finished, Run Control offers "Open in player" below the log.

## The night: facts, model, matches, tables (63_overnight.sh)

One command for a local Loomy test set (about 350 recordings): facts on the CPU, `evaluate.py` of the project chunk by chunk on the GPU
with the prediction saver, `add-run` per chunk, `match`, `compact`, `export`. Result: `NIGHT_STORE` (Query & Cohorts tab,
`62_metrics.sh`) and `NIGHT_STORE/export/` (Parquet tables + `metrics.csv` for DuckDB or a notebook). Guide:
`docs/runbooks/OVERNIGHT_A6000.md`.

```sh
sh commands/63_overnight.sh --rehearse      # first: a few recordings, 10-15 minutes, own folders (<store>_rehearsal)
sh commands/63_overnight.sh                 # the night; again = continue, finished chunks are not repeated
sh commands/63_overnight.sh --tune          # once per machine, 40-90 minutes: the fastest speed settings; saves the loader processes for the next night
sh commands/63_overnight.sh --check | --status | --export
```

Settings (all `NIGHT_*`, in `env.local.sh`; `NIGHT_DATA` and `NIGHT_STORE` have no default): `NIGHT_CHECKPOINT` (default as
`25_eval_capture.sh`), `NIGHT_CHECKPOINTS` ("name=path;name=path": several models one after another), `NIGHT_CONFIG`,
`NIGHT_DATASET_NAME`, `NIGHT_DATASET_VERSION` (a number, default 14), `NIGHT_SPLIT`, `NIGHT_BATCH` (auto: as `--tune` found, else 8), `NIGHT_CHUNK` (auto: 100, rounded to a
multiple of the batch; on auto a run that goes on keeps both numbers), `NIGHT_WORKERS` (auto: as `--tune` found), `NIGHT_LEAN` (1: less work in the evaluator's main process, same boxes), `NIGHT_READ_AHEAD` (auto / 1 / 0: the next part's files into free memory), `NIGHT_COPY_AHEAD` (auto / 1 / 0), `NIGHT_TUNE_MINUTES` (90), `NIGHT_PARALLEL` (0: facts first; 1: facts beside the GPU), `NIGHT_PROGRESS_S` (seconds between progress lines of the facts), `NIGHT_PROJECT_METRICS` (1: the evaluator also calculates its own metrics, slow), `RUN_LOG_LEVEL` (debug / info), `NIGHT_CHUNK_TIMEOUT_S`,
`NIGHT_RUN_NAME`, `NIGHT_BASE` (a store with finished scene facts of the same dataset version, only read; `NIGHT_STORE` is then the results folder of this one model), `NIGHT_TRAINING_RUN` (the training run id of `NIGHT_CHECKPOINT`,
noted with the results; downloads nothing), `NIGHT_EVAL_RANGE` (metres, or `"100 Pedestrian=60"`; empty: read from the evaluator's settings; labels and boxes beyond it count nowhere). Runs detached over SSH like the other long commands (`GTWB_DETACH`).

## Is our AP the project's mAP? (67_compare_ap.sh)

Run Control: **Compare our AP with the project's mAP**. Needs the GPU and a checkpoint, 15 to 30 minutes for 24 recordings (estimate). It evaluates these recordings once, lets the
project calculate its own metrics, calculates ours from the same boxes and prints both per class and distance, with the difference.

```
NIGHT_DATA=/data/loomy NIGHT_STORE=/data/results NIGHT_CHECKPOINT=/models/last.ckpt sh commands/67_compare_ap.sh
```

- Results: the end of the log, and `ap_check.txt` / `.json` in `<NIGHT_STORE>_ap_check_rehearsal/night_ap_check/`. No night is touched.
- It copies the project's way with ignore areas (read from the config), so this table can differ from the AP on the Scorecard, where ignore areas count nowhere.
- "WITH PROBLEMS: 2 of 24 recordings are not in the comparison" (exit 1): the table is right for the others.
- "finished WITHOUT a comparison" (exit 1): the project wrote no `metrics.csv`, or its columns have other names than expected. The log says which.

## A model run in a folder of its own (65_take_run.sh)

Copies a run with its matches and sensor set out of a shared store into a results folder (Run Control: "Take over an earlier model run"; Storage: "Own folder ...").
No GPU; the store it comes from and the scene facts are only read.

```sh
TAKE_FROM=/data/store TAKE_RUN=model_b TAKE_STORE=/data/store_results/model_b TAKE_BASE=/data/store sh commands/65_take_run.sh
TAKE_MODE=match ... sh commands/65_take_run.sh      # after exit code 1: compare its boxes with these scene facts (CPU)
```

## Record a short training (72_record_training.sh)

Trains the model of the project for a short time and records what the detection head does while it learns (Run Control: "Record a short training"; result: tab "Head in training"). GPU. The project is not changed, only the split TRAIN is read, nothing is sent anywhere. What the pictures mean: `features/training_recorder.md`.

```sh
sh commands/72_record_training.sh                                                      # smoke test: 20 steps, says in sentences what works
TRAIN_MODE=finetune TRAIN_CHECKPOINT=/models/last.ckpt sh commands/72_record_training.sh
TRAIN_MODE=night TRAIN_HOURS=8 sh commands/72_record_training.sh
```

Exit 0 = recorded; 1 = the training failed or something was not recorded (the log says what); 2 = a setting cannot be used.

## Is the tracking worth it? (73_head_choices.sh)

One evaluated run with saved head inputs again: no tracked queries, fewer of them, no own motion. One table ([guide](../features/head_choices.md)).

```sh
HC_FROM_RUN=<run> sh commands/73_head_choices.sh
```

## Check checkpoints on unseen recordings (74_check_checkpoints.sh)

Every saved checkpoint of a recorded training looks at the same unseen validation recordings; one table says what each step finds (Run Control: "Check checkpoints on unseen recordings"). GPU. Only validation data, never the test split ([guide](../features/check_checkpoints.md)).

```sh
HO_TRAINING=<name> HO_DATA=/data/loomy sh commands/74_check_checkpoints.sh               # rehearsal: 2 recordings, first and last checkpoint
HO_MODE=all HO_TRAINING=<name> HO_DATA=/data/loomy sh commands/74_check_checkpoints.sh   # 30 recordings, every checkpoint
```

Exit 0 = done; 1 = some steps failed (start again: finished captures are not repeated); 2 = a setting cannot be used.

## Anywhere, no GPU

These commands help with setup:
- `00_dry_run.sh` and `01_dry_run_trifocal.sh` check the environment and print the plan.
- `90_list_stages.sh` lists the stages.
- `10_prepare_local_testdata.sh` copies the 20-frame test data into `artifacts/data/`.

## Keep running when SSH drops (built in)

Nothing to set up and nothing to install (no tmux or screen): **long commands started from an SSH terminal detach
by themselves.** The workbench (`60_workbench.sh`), captures and evals (`2x`), the full runs (`21`, `31`), stage
re-runs, the AEB overnight and the remote data commands keep running when the connection drops. The terminal looks
as before: it follows the output (with colours) and ends with the command's exit code, so `sh a.sh && sh b.sh` still
chains. **Ctrl-C there only stops watching** and asks whether to stop the command as well.

```sh
sh commands/60_workbench.sh                  # over SSH: runs detached as "workbench" (one at a time), terminal follows it
sh commands/70_session.sh                    # what runs detached, and what ended with which exit code
sh commands/70_session.sh attach [name]      # follow it again after reconnecting (default: the newest running one)
sh commands/70_session.sh stop <name>|all    # stop it (Ctrl-C to its processes, then TERM, then KILL); asks first
sh commands/70_session.sh restart            # the workbench again with the same arguments (05_update.sh does this)
sh commands/70_session.sh run <script> [args]   # any commands/ script detached, returning at once
```

After a disconnect: ssh in again with the same `-L` port forward and reload the browser page (Run Control, logs and
the views continue); `attach` shows the live output. Runs started from Run Control were always independent of SSH
(own process session); they are never detached a second time.

When it detaches: a long command, over SSH (`SSH_CONNECTION`), from a terminal, not already inside tmux / screen.
`GTWB_DETACH=1` always (also on a local terminal), `GTWB_DETACH=0` never (the old behaviour: the command lives and
dies with the terminal), `GTWB_FOLLOW=0` starts it and returns at once. How: `tools/session/gtsession.py` (stdlib
python) forks into a new session without a terminal, so the hang-up of the SSH session never reaches the command; a
small supervisor records the exit code. Output and state: `artifacts/command_runs/_detached/<name>.out` / `.json`
(the command line, times and exit code; never the environment); the run folder (`log.txt`, `exit_code`) is written
as before. Needs Linux or macOS; elsewhere the command runs in the terminal with a note.

## Running processes: list and stop

Ctrl-C stops a command, its heartbeat and its worker processes, and records exit 130 in the run folder.
For anything still running (a command started in another terminal or over SSH, a run that hangs, or a
heartbeat left over from a wrapper older than this fix), use `95_processes.sh`:

```sh
sh commands/95_processes.sh                 # list: one group per started command, with run folder, RAM, GPU memory
sh commands/95_processes.sh stop 12345      # stop one group (a pid from the list works too)
sh commands/95_processes.sh stop --only 12345   # just that one process
sh commands/95_processes.sh stop stale      # every group marked STALE (leftovers with no real work running)
sh commands/95_processes.sh stop all        # everything listed (asks first; -y skips the question)
```

Stopping first sends Ctrl-C (so the validator still writes its report), then SIGTERM after `STOP_GRACE_S`
seconds (default 20), then SIGKILL. The run folder gets `.done` and `exit_code` 143. Only your own processes of
this workspace are listed, and never the shell you run it from.

## Typical sequence on the A6000

```sh
cp commands/env.example.sh commands/env.local.sh      # set GTVAL_PYTHON and TRIFOCAL_CHECKPOINT_PATH
sh commands/52_sensors_remote_config.sh               # no checkpoint: real sensor data
sh commands/60_workbench.sh                           # look at it in the Sensor Player
sh commands/22_quick_trifocal_local.sh                # with checkpoint, local data
sh commands/20_quick_trifocal_remote.sh               # with checkpoint, remote data
sh commands/21_full_trifocal_remote.sh                # full validation, report zip
```

The GPU and capture commands stop with a clear message if the Python they use cannot import torch.

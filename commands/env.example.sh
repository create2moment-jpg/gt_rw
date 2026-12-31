# Copy to commands/env.local.sh (git-ignored) and adapt. Sourced by every script in commands/.

# --- model environment (torch + the reference's requirements): needed by every GPU / capture command
# export GTVAL_PYTHON="$HOME/venvs/model/bin/python"      # or activate the virtualenv before running

# --- checkpoints (only for the "with checkpoint" commands)
export TRIFOCAL_CHECKPOINT_PATH="/path/to/1v5r_trifocal.ckpt"   # sparse_detection_temporal_1v5r_loomy_trifocal
export GT_CHECKPOINT_PATH="/path/to/gt.ckpt"                     # sparse_detection_temporal_ground_truth_loomy

# --- data
# The CONFIG decides where Loomy reads from (its definitions.py):
#   use_local_dataset=True  (default) -> the config's local_dataset_basepath
#   use_local_dataset=False (remote)  -> the config's dataset_basepath (Azure; needs Azure access here)
export REMOTE_SPLIT="TEST"          # split for the remote commands
export LOCAL_SPLIT="TINY_VAL"       # split for the local commands (tiny_test)
# export LOCAL_DATA_ROOT="artifacts/data/dyo_ground_truth_loomy"   # optional: replace the config's local path

# --- only some Loomy splits (split SHA = split_hash of the dataset index, as in the Loomy browser):
#     sensor export, data checks, validation and evaluation then read only those recordings
# export SPLIT_SHA="0123abc,4567def"   # comma-separated; full SHA or a unique prefix of >= 7 characters

# --- evaluate a checkpoint (25_eval_capture.sh): one capture to look at in the workbench
# export EVAL_CONFIG="sparse_detection_temporal_1v5r_loomy_trifocal"
# export EVAL_CHECKPOINT_PATH=""      # default: TRIFOCAL_CHECKPOINT_PATH / GT_CHECKPOINT_PATH by config
# export EVAL_DATA="remote"           # remote | local | mirror (a local copy made by 16_mirror_split.sh)
# export MIRROR_DIR=""                # EVAL_DATA=mirror: this mirror folder (default: the newest complete mirror
                                      # for EVAL_CONFIG / EVAL_SPLIT / SPLIT_SHA under MIRROR_ROOT)
# export EVAL_SPLIT="TEST"            # local test data: TINY_VAL
# export EVAL_SEQUENCES="1"
# export EVAL_FRAMES="20"
# export EVAL_LEVEL="explain"         # explain (FP Backtrace) | detailed | standard | minimal | full
# export EVAL_WORKERS="8"             # DataLoader workers (default 0); sequence order is kept; needs EVAL_FRAMES
# export EVAL_PARALLEL="4"            # captures at once, each on its own share of the recordings (default 1)
# export SENSOR_WORKERS="8"           # the same for the sensor exports 51 / 52

# --- local mirror of a remote split / split SHAs (16_mirror_split.sh; model env + Azure; W33 step 4)
# export MIRROR_CONFIG="sparse_detection_temporal_1v5r_loomy_trifocal"   # default EVAL_CONFIG; split: REMOTE_SPLIT
# export MIRROR_RUN=1                 # download (default: dry run that prints what would be downloaded)
# export MIRROR_ALL=1                 # allow mirroring a whole split (no SPLIT_SHA; can be terabytes)
# export MIRROR_ROOT="/nvme/gt_workbench/data_mirror"   # default <workspace>/artifacts/data_mirror (git-ignored)
# export MIRROR_CONCURRENCY="16"      # parallel downloads inside Loomy (default 4)

# --- sensor state store (62_metrics.sh): the folder `python -m sensor_state build --out ...` wrote; it needs a run and a match set
# export SENSOR_STATE_STORE="/data/sensor_state/store"
# export METRICS_QUERY="my_lane_highway"   # an example of commands/queries (without .sql); several: comma separated

# --- sensor-only commands (no checkpoint)
export SENSOR_CONFIG="sparse_detection_temporal_1v5r_loomy_trifocal"   # or sparse_detection_temporal_ground_truth_loomy
export SENSOR_SEQUENCES="1"         # sequences to export: a number (the first N) or comma-separated names;
                                    # remove / comment out to export all sequences of the split
export SENSOR_FRAMES="20"           # frames per sequence to export (from the sequence start)

# --- model validation (20/21/22/30/31/40): sequences and frames of each data capture
# export VAL_SEQUENCES="1"          # a number (the first N) or comma-separated names; time grows with sequences x frames
# export VAL_FRAMES="20"            # frames per capture (--quick lowers it per stage)
# export VAL_WORKERS="8"            # DataLoader workers of every capture (default 0; W33)

# --- export reuse: identical exports (config, split, data source, sequences, frames, capture version) are reused
# instead of downloading again; set FORCE_EXPORT=1 for one fresh export
# export FORCE_EXPORT=1

# --- run folders: every command writes <root>/<date_time>_<script>/ with log.txt, command.txt, env.txt,
#     exit_code (and the validation report / a link to the exported bundle); <root>/latest points to the newest
# export COMMAND_RUNS_ROOT="/data/gt_workbench/command_runs"   # default <workspace>/artifacts/command_runs
# export HEARTBEAT_S="30"           # progress heartbeat in seconds (0 = off)
# export RUN_PROFILER="1"           # where does the time go? report in <run folder>/report/ (default off; features/profiling.md)
# export GTWB_DETACH="auto"         # long commands over SSH run detached and survive a dropped connection
#                                   # (auto | 1 = also locally | 0 = never); see commands/README.md
# export STOP_GRACE_S="20"          # 95_processes.sh stop: seconds after Ctrl-C before SIGTERM

# --- the night (63_overnight.sh): facts + model + matches + tables from a local Loomy test set; guide docs/runbooks/OVERNIGHT_A6000.md
# export NIGHT_DATA="/data/loomy_test"           # the local Loomy folder (read only)
# export NIGHT_STORE="/data/night/store"         # NEW folder; state and chunks go to <NIGHT_STORE>.night
# export NIGHT_BATCH="auto"                      # recordings at once, auto = as Tune found; NIGHT_CHUNK="auto" per evaluator run
# export NIGHT_DATASET_VERSION="14"              # a number; NIGHT_DATASET_NAME="dyo_ground_truth"; NIGHT_SPLIT="TEST"
# export NIGHT_PARALLEL="0"                      # 1 = facts beside the GPU run
# export NIGHT_TUNE_MINUTES="90"                 # 63_overnight.sh --tune: the longest time for all trials; NIGHT_TUNE_LOOK="0" = without the profiler at its end

# --- workbench
# export WORKBENCH_PORT="8765"      # default; a busy port moves to the next free one

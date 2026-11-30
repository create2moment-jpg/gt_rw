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

# --- sensor-only commands (no checkpoint)
export SENSOR_CONFIG="sparse_detection_temporal_1v5r_loomy_trifocal"   # or sparse_detection_temporal_ground_truth_loomy
export SENSOR_FRAMES="20"           # frames per sequence to export

# --- workbench
# export WORKBENCH_PORT="8765"      # default; a busy port moves to the next free one

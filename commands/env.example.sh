# Copy to commands/env.local.sh (git-ignored) and adapt. Sourced by every script in commands/.

# model environment interpreter (torch + the reference's requirements); leave unset to use the active virtualenv
# export GTVAL_PYTHON="$HOME/venvs/model/bin/python"

# lightweight online model: 1 FC1 camera (trifocal crops) + 5 radars
export TRIFOCAL_CHECKPOINT_PATH="/path/to/1v5r_trifocal.ckpt"

# GT model (sparse_detection_temporal_ground_truth_loomy)
export GT_CHECKPOINT_PATH="/path/to/gt.ckpt"

# remote Loomy data split (Loomy reads the config's Azure base path; needs Azure access on this machine)
export REMOTE_SPLIT="TEST"

# local copy of the reference's 20-frame test data (for the local GT run); see 10_prepare_local_testdata.sh
export LOCAL_DATA_ROOT="artifacts/data/dyo_ground_truth_loomy"

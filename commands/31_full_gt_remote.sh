#!/usr/bin/env sh
# GPU, ~2 h on an A6000: full validation of the GT model on remote data, plus the report zip.
. "$(dirname "$0")/_common.sh"
use_model_python
need GT_CHECKPOINT_PATH
if [ -n "${SPLIT_SHA:-}" ]; then set -- --split-sha "$SPLIT_SHA" "$@"; fi   # only these Loomy split SHAs
run_validation \
  --config-name sparse_detection_temporal_ground_truth_loomy \
  --sequences "${VAL_SEQUENCES:-1}" --frames "${VAL_FRAMES:-20}" \
  --checkpoint "$GT_CHECKPOINT_PATH" \
  --split "${REMOTE_SPLIT:-TEST}" \
  --overrides loomy_data_config.use_local_dataset=False \
  --bundle-report "$@"

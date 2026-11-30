#!/usr/bin/env sh
# GPU, ~1-2 h on an A6000: full validation of the 1v5r trifocal model on remote data, plus the report zip.
. "$(dirname "$0")/_common.sh"
use_model_python
need TRIFOCAL_CHECKPOINT_PATH
if [ -n "${SPLIT_SHA:-}" ]; then set -- --split-sha "$SPLIT_SHA" "$@"; fi   # only these Loomy split SHAs
run_validation \
  --config-name sparse_detection_temporal_1v5r_loomy_trifocal \
  --sequences "${VAL_SEQUENCES:-1}" --frames "${VAL_FRAMES:-20}" \
  --checkpoint "$TRIFOCAL_CHECKPOINT_PATH" \
  --split "${REMOTE_SPLIT:-TEST}" \
  --overrides loomy_data_config.use_local_dataset=False \
  --bundle-report "$@"

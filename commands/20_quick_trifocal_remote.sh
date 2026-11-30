#!/usr/bin/env sh
# GPU, minutes: 1v5r trifocal checkpoint loads into the config, Loomy streams remote frames, capture works (S0-S2).
. "$(dirname "$0")/_common.sh"
use_model_python
need TRIFOCAL_CHECKPOINT_PATH
if [ -n "${SPLIT_SHA:-}" ]; then set -- --split-sha "$SPLIT_SHA" "$@"; fi   # only these Loomy split SHAs
run_validation --quick --stages S0,S1,S2 \
  --config-name sparse_detection_temporal_1v5r_loomy_trifocal \
  --sequences "${VAL_SEQUENCES:-1}" --frames "${VAL_FRAMES:-20}" \
  --checkpoint "$TRIFOCAL_CHECKPOINT_PATH" \
  --split "${REMOTE_SPLIT:-TEST}" \
  --overrides loomy_data_config.use_local_dataset=False "$@"

#!/usr/bin/env sh
# GPU, minutes: GT model on the local 20-frame test data (S0-S2). Run 10_prepare_local_testdata.sh first.
. "$(dirname "$0")/_common.sh"
use_model_python
need GT_CHECKPOINT_PATH
if [ -n "${SPLIT_SHA:-}" ]; then set -- --split-sha "$SPLIT_SHA" "$@"; fi   # only these Loomy split SHAs
run_validation --quick --stages S0,S1,S2 \
  --config-name sparse_detection_temporal_ground_truth_loomy \
  --sequences "${VAL_SEQUENCES:-1}" --frames "${VAL_FRAMES:-20}" \
  --checkpoint "$GT_CHECKPOINT_PATH" \
  --data-root "${LOCAL_DATA_ROOT:-artifacts/data/dyo_ground_truth_loomy}" \
  --split TINY_VAL "$@"

#!/usr/bin/env sh
# GPU, minutes, WITH checkpoint, LOCAL data: the trifocal config's own local_dataset_basepath (use_local_dataset
# is True by default in the capture; set LOCAL_DATA_ROOT to use another local copy).
. "$(dirname "$0")/_common.sh"
use_model_python
need TRIFOCAL_CHECKPOINT_PATH
if [ -n "${SPLIT_SHA:-}" ]; then set -- --split-sha "$SPLIT_SHA" "$@"; fi   # only these Loomy split SHAs
set -- --quick --stages S0,S1,S2 \
  --config-name sparse_detection_temporal_1v5r_loomy_trifocal \
  --sequences "${VAL_SEQUENCES:-1}" --frames "${VAL_FRAMES:-20}" \
  --checkpoint "$TRIFOCAL_CHECKPOINT_PATH" \
  --split "${LOCAL_SPLIT:-TINY_VAL}" "$@"
if [ -n "${LOCAL_DATA_ROOT_TRIFOCAL:-}" ]; then set -- "$@" --data-root "$LOCAL_DATA_ROOT_TRIFOCAL"; fi
run_validation "$@"

#!/usr/bin/env sh
# GPU: re-run single stages after a fix (1v5r trifocal, remote data), e.g.  sh commands/40_stage_rerun.sh S3
# or  sh commands/40_stage_rerun.sh S3,S5 --quick
. "$(dirname "$0")/_common.sh"
use_model_python
need TRIFOCAL_CHECKPOINT_PATH
if [ $# -lt 1 ]; then
  echo "usage: sh commands/40_stage_rerun.sh S3[,S5] [more validator options]" >&2
  exit 2
fi
STAGES="$1"
shift
if [ -n "${SPLIT_SHA:-}" ]; then set -- --split-sha "$SPLIT_SHA" "$@"; fi   # only these Loomy split SHAs
run_validation --stages "$STAGES" \
  --config-name sparse_detection_temporal_1v5r_loomy_trifocal \
  --sequences "${VAL_SEQUENCES:-1}" --frames "${VAL_FRAMES:-20}" \
  --checkpoint "$TRIFOCAL_CHECKPOINT_PATH" \
  --split "${REMOTE_SPLIT:-TEST}" \
  --overrides loomy_data_config.use_local_dataset=False "$@"

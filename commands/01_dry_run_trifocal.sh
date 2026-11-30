#!/usr/bin/env sh
# Works anywhere: dry run with the lightweight 1v5r trifocal config and remote data (lidar checks SKIP).
. "$(dirname "$0")/_common.sh"
use_workspace_python
run_validation --dry-run \
  --config-name sparse_detection_temporal_1v5r_loomy_trifocal \
  --split "${REMOTE_SPLIT:-TEST}" \
  --overrides loomy_data_config.use_local_dataset=False "$@"
